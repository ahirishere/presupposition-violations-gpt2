"""Model access, token positions, log-probabilities and patching."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .stimuli import Pair

MODEL_NAME = "gpt2-large"


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(name: str = MODEL_NAME, device: str | None = None):
    from transformer_lens import HookedTransformer

    torch.set_grad_enabled(False)
    model = HookedTransformer.from_pretrained(name, device=device or pick_device())
    model.eval()
    return model


# --- token positions ---------------------------------------------------------

def str_tokens(model, tokens) -> list[str]:
    return [model.tokenizer.decode([t]) for t in tokens[0].tolist()]


def trigger_position(p_tok, c_tok) -> int:
    """First position at which the test and control sentences differ."""
    for i in range(min(p_tok.shape[1], c_tok.shape[1])):
        if p_tok[0, i] != c_tok[0, i]:
            return i
    raise ValueError("test and control sentences are identical")


def never_position(tokens: list[str]) -> int:
    """Position of "never", from which the participle is predicted."""
    return next(i for i, t in enumerate(tokens) if "never" in t.lower())


def participle_search_position(tokens: list[str], participle: str) -> int:
    """Position before the first token that contains the participle."""
    for i, t in enumerate(tokens):
        if participle.lower() in t.lower().strip():
            return i - 1
    return never_position(tokens) + 1


# --- measurement -------------------------------------------------------------

@dataclass
class Item:
    """A tokenized pair with its unpatched log-probabilities."""

    pair: Pair
    p_tok: torch.Tensor
    c_tok: torch.Tensor
    trigger: int
    p_pos: int
    c_pos: int
    base_p: float
    base_c: float

    @property
    def effect(self) -> float:
        """Equation (8): log P(target | test) - log P(target | control)."""
        return self.base_p - self.base_c

    @property
    def p_target(self) -> int:
        return self.p_tok[0, self.p_pos + 1].item()

    @property
    def c_target(self) -> int:
        return self.c_tok[0, self.c_pos + 1].item()

    def recovery(self, patched_p: float) -> float:
        """Share of the effect removed by a patch into the test sentence.

        Set to 0 for near-zero effects, as in the original scripts."""
        if abs(self.effect) < 0.01:
            return 0.0
        return 1 - (patched_p - self.base_c) / self.effect


def next_token_logprob(model, tokens, position: int) -> float:
    logits = model(tokens)[0, position]
    return torch.log_softmax(logits, dim=-1)[tokens[0, position + 1]].item()


def prepare(model, pair: Pair, *, rule: str = "never") -> Item:
    """Tokenize a pair and measure both sentences at the test sentence's index."""
    p_tok, c_tok = model.to_tokens(pair.test), model.to_tokens(pair.control)
    p_str = str_tokens(model, p_tok)
    if rule == "never":
        position = never_position(p_str)
    elif rule == "participle":
        position = participle_search_position(p_str, pair.participle)
    else:
        raise ValueError(rule)
    return Item(
        pair, p_tok, c_tok, trigger_position(p_tok, c_tok), position, position,
        next_token_logprob(model, p_tok, position),
        next_token_logprob(model, c_tok, position),
    )


def continuation_logprob(model, context: str, continuation: str) -> float:
    """Summed log-probability of a whole continuation (Appendix F, setup 2)."""
    tokens = model.to_tokens(context + continuation)
    start = model.to_tokens(context).shape[1]
    logprobs = torch.log_softmax(model(tokens)[0, :-1], dim=-1)
    picked = logprobs.gather(1, tokens[0, 1:, None]).squeeze(1)
    return picked[start - 1:].sum().item()


# --- caching and patching ----------------------------------------------------

def cache_hooks(model, tokens, hook: str, layers=None) -> dict[int, torch.Tensor]:
    """{layer: activation} for a per-layer hook such as "attn.hook_v"."""
    layers = range(model.cfg.n_layers) if layers is None else sorted(set(layers))
    names = {f"blocks.{l}.{hook}": l for l in layers}
    _, cache = model.run_with_cache(tokens, names_filter=lambda n: n in names)
    return {l: cache[n][0] for n, l in names.items()}


def value_hooks(head_sets, source, position: int):
    """Hooks that patch head_sets[i] in batch row i with values from `source`."""
    by_layer: dict[int, list[tuple[int, int]]] = {}
    for row, heads in enumerate(head_sets):
        for layer, head in heads:
            by_layer.setdefault(layer, []).append((row, head))

    def make(layer, targets):
        def patch(value, hook):
            for row, head in targets:
                value[row, position, head] = source[layer][position, head]
            return value
        return patch

    return [(f"blocks.{l}.attn.hook_v", make(l, t)) for l, t in by_layer.items()]


def patch_values(model, tokens, position, target, head_sets, source, batch_size=20):
    """Log P(target) after value patching, one result per head set.

    `position` is (patch position, measurement position); `source` is
    {layer: value vectors} from the donor run.
    """
    patch_pos, measure_pos = position
    out: list[float] = []
    for i in range(0, len(head_sets), batch_size):
        chunk = head_sets[i:i + batch_size]
        logits = model.run_with_hooks(
            tokens.expand(len(chunk), -1),
            fwd_hooks=value_hooks(chunk, source, patch_pos),
        )
        out += torch.log_softmax(logits[:, measure_pos], dim=-1)[:, target].tolist()
    return out


def patched_effects(model, item: Item, head_sets, control_v=None) -> list[float]:
    """The effect left after patching control values into the test sentence at
    the trigger verb, one result per head set."""
    if control_v is None:
        layers = {l for heads in head_sets for l, _ in heads}
        control_v = cache_hooks(model, item.c_tok, "attn.hook_v", layers)
    patched = patch_values(model, item.p_tok, (item.trigger, item.p_pos),
                           item.p_target, head_sets, control_v)
    return [x - item.base_c for x in patched]


def patch_recoveries(model, item: Item, head_sets, control_v=None) -> list[float]:
    """Necessity: the share of the effect removed by the same patch."""
    return [item.recovery(x + item.base_c)
            for x in patched_effects(model, item, head_sets, control_v)]


def reverse_patch_penalty(model, item: Item, heads) -> float:
    """Sufficiency: test values into the control sentence. Returns the change in
    the control's log-probability (negative = suppression was induced)."""
    test_v = cache_hooks(model, item.p_tok, "attn.hook_v", {l for l, _ in heads})
    [patched] = patch_values(model, item.c_tok, (item.trigger, item.c_pos),
                             item.c_target, [heads], test_v)
    return patched - item.base_c


def head_logit(model, z, head, target: int) -> float:
    """One head's output, through W_O, onto the target's unembedding vector.

    `z` holds the head outputs of one layer at the measurement position.
    """
    layer, h = head
    return (z[h] @ model.W_O[layer, h] @ model.W_U[:, target]).item()

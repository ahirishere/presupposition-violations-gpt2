"""Patching logic on a tiny random model, so no download is needed."""

import pytest
import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig

from presup_circuit import core


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    return HookedTransformer(HookedTransformerConfig(
        n_layers=3, n_heads=4, d_model=32, d_head=8, n_ctx=16, d_vocab=50,
        act_fn="gelu", device="cpu"))


@pytest.fixture(scope="module")
def tokens():
    test = torch.tensor([[0, 5, 7, 9, 11, 13]])
    control = torch.tensor([[0, 5, 8, 9, 11, 13]])
    return test, control


def test_trigger_is_first_difference(tokens):
    assert core.trigger_position(*tokens) == 2


def test_patching_with_own_values_changes_nothing(model, tokens):
    test, _ = tokens
    own = core.cache_hooks(model, test, "attn.hook_v")
    heads = [(l, h) for l in range(3) for h in range(4)]
    [patched] = core.patch_values(model, test, (2, 4), 13, [heads], own)
    assert patched == pytest.approx(core.next_token_logprob(model, test, 4), abs=1e-5)


def test_batched_patching_equals_one_at_a_time(model, tokens):
    test, control = tokens
    source = core.cache_hooks(model, control, "attn.hook_v")
    sets = [[(0, 1)], [(1, 2), (2, 3)], [(2, 0)]]
    batched = core.patch_values(model, test, (2, 4), 13, sets, source)
    single = [core.patch_values(model, test, (2, 4), 13, [s], source)[0] for s in sets]
    assert batched == pytest.approx(single, abs=1e-5)


def test_patching_only_touches_the_named_head_and_position(model, tokens):
    test, control = tokens
    source = core.cache_hooks(model, control, "attn.hook_v")
    before = core.cache_hooks(model, test, "attn.hook_v")
    seen = {}
    hooks = core.value_hooks([[(1, 2)]], source, 2)
    hooks.append(("blocks.1.attn.hook_v", lambda v, hook: seen.update(v=v.clone())))
    model.run_with_hooks(test, fwd_hooks=hooks)
    changed = (seen["v"][0] - before[1]).abs().sum(-1) > 1e-6
    assert changed.nonzero().tolist() == [[2, 2]]


def test_head_logits_sum_to_the_attention_contribution(model, tokens):
    test, _ = tokens
    z = core.cache_hooks(model, test, "attn.hook_z", [1])[1]
    out = core.cache_hooks(model, test, "hook_attn_out", [1])[1]
    total = sum(core.head_logit(model, z[4], (1, h), 13) for h in range(4))
    expected = (out[4] - model.b_O[1]) @ model.W_U[:, 13]
    assert total == pytest.approx(expected.item(), abs=1e-4)


def test_recovery_endpoints():
    item = core.Item(None, None, None, 2, 4, 4, base_p=-3.0, base_c=-1.0)
    assert item.effect == -2.0
    assert item.recovery(-3.0) == 0.0
    assert item.recovery(-1.0) == 1.0
    assert item.recovery(-2.0) == 0.5

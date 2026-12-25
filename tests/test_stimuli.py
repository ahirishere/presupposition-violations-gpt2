"""Stimulus counts, wording and token alignment (tokenizer only, no model)."""

import pytest

from presup_circuit.core import never_position
from presup_circuit.stimuli import inventory, make_pairs, pooled_pairs

ALIGNED = ["stopped", "quit", "ceased", "continued", "kept", "began", "still"]


@pytest.fixture(scope="module")
def tokenize():
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained("gpt2-large")
    except OSError:
        pytest.skip("GPT-2 tokenizer is not available offline")
    return lambda text: ["<BOS>"] + [tok.decode([i]) for i in tok(text)["input_ids"]]


def test_inventory_matches_table_a1():
    assert inventory() == {"cessation": 36, "continuation": 24, "inception": 24,
                           "habitual": 12, "still": 24}
    assert len(pooled_pairs(["stopped", "quit", "ceased"], 12)) == 36


def test_example_sentences():
    pair = make_pairs("stopped")[0]
    assert pair.test == "Mary stopped smoking. But she had never smoked before."
    assert pair.control == "Mary started smoking. But she had never smoked before."
    assert make_pairs("used to")[0].test_context == "Mary used to smoke."
    assert make_pairs("still")[0].control_context == "Mary now smokes."


def test_eleven_item_set_drops_swim():
    assert "swim" not in {p.activity for p in make_pairs("stopped", 11)}
    assert len(make_pairs("stopped", 11)) == 11


def test_participles_are_single_tokens_except_swum(tokenize):
    multi = [p.participle for p in make_pairs("stopped", 12)
             if len(tokenize(" " + p.participle)) != 2]
    assert multi == ["swum"]


@pytest.mark.parametrize("condition", ALIGNED)
def test_pairs_are_token_aligned(tokenize, condition):
    for p in make_pairs(condition, 12):
        assert never_position(tokenize(p.test)) == never_position(tokenize(p.control))

import torch

from langwm.models import ActionVocab, DeltaEncoder, Describer, Predictor, Validator, build_lm
from langwm.models.reasoner import Reasoner, build_messages, clean_output
from langwm.text_codec import WordCodec

TEXTS = ["You are at countertop 1. On the countertop 1, you see a mug 1. You are holding nothing.",
         "You pick up the mug 1 from the countertop 1.", "Nothing changes."]
TRS = [{"action": "PickupObject", "action_args": ["mug"], "delta_text": TEXTS[1], "state_text_t": TEXTS[0],
        "command": "take mug 1 from countertop 1"}]


def test_predictor_modes_and_identity_init():
    vocab = ActionVocab.build(TRS)
    z = torch.randn(3, 16, 24)
    verb, args = vocab.encode_batch(["PickupObject"] * 3, [["mug"], ["mug", "fridge"], []])
    for mode in ("action", "action+delta", "delta"):
        p = Predictor(24, 16, len(vocab.verbs), len(vocab.args), d_cond=8, cond_mode=mode, d_model=32, depth=1,
                      heads=2)
        out = p(z, verb, args, torch.randn(3, 8))
        assert out.shape == z.shape
        assert torch.allclose(out, z)  # zero-init head => starts as the copy baseline
    p = Predictor(24, 16, len(vocab.verbs), len(vocab.args), d_cond=8, cond_mode="action+hidden", d_model=32,
                  depth=1, heads=2, hidden_dim=40)
    assert p(z, verb, args, hidden=torch.randn(3, 40)).shape == z.shape


def test_delta_encoder_bow_and_empty():
    codec = WordCodec.build(TEXTS)
    enc = DeltaEncoder(d_cond=8, backend="bow", codec=codec)
    c = enc(["You pick up the mug 1.", ""])
    assert c.shape == (2, 8)
    assert torch.allclose(c[1], enc.empty)


def test_describer_trains_and_generates():
    codec = WordCodec.build(TEXTS)
    lm = build_lm("", tiny=True, vocab_size=codec.vocab_size, eos_id=codec.eos_id)
    d = Describer(24, lm, codec, n_queries=4, resampler_layers=1, max_text_len=32)
    z = torch.randn(2, 16, 24)
    loss = d(z, TEXTS[:2])
    loss.backward()
    assert torch.isfinite(loss)
    out = d.generate(z, max_new_tokens=5)
    assert len(out) == 2 and all(isinstance(s, str) for s in out)


def test_validator_copy_gain():
    z_t, z_next = torch.zeros(4, 8, 6), torch.ones(4, 8, 6)
    s = Validator.score(z_next.clone(), z_next, z_t)
    assert torch.allclose(s["gain_mse"], torch.ones(4))
    s = Validator.score(z_t.clone(), z_next, z_t)
    assert torch.allclose(s["gain_mse"], torch.zeros(4))


def test_reasoner_prompt_and_oracle():
    msgs = build_messages(TEXTS[0], "take mug 1 from countertop 1", TRS)
    assert msgs[0]["role"] == "system" and msgs[-1]["content"].endswith("Changes:")
    assert clean_output("- You pick up the mug 1.\n- The fridge 1 is now open.\n\nExtra") == \
        "You pick up the mug 1. The fridge 1 is now open."
    deltas, _ = Reasoner("oracle")(TRS)
    assert deltas == [TEXTS[1]]

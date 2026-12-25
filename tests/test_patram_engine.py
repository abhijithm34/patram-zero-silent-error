"""Unit tests for Patram engine JSON-span scoring (F1), stubbed generation, and baselines."""

import unittest
from unittest.mock import MagicMock, patch

import torch
from PIL import Image

from src.patram_engine import (
    ask_patram_v2,
    extract_target_field_scores,
    find_top_level_json_value_span,
    load_patram_model,
    run_baseline_hardened,
    run_baseline_raw,
)


class _FakeTokenizer:
    def __init__(self, tokens):
        self.tokens = tokens

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "<prompt>"

    def decode(self, ids, skip_special_tokens=True):
        if isinstance(ids, list):
            return "".join(self.tokens[i] for i in ids)
        return self.tokens[ids]


class _FakeOutput:
    def __init__(self, seq, scores):
        self.sequences = seq
        self.scores = scores


class _FakeModel:
    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self, tokens, logit_overrides=None, vocab_size=10):
        self.tokens = tokens
        self.logit_overrides = logit_overrides or {}
        self.vocab_size = vocab_size

    def generate(self, **kwargs):
        scores = []
        for idx in range(len(self.tokens)):
            logits = torch.full((1, self.vocab_size), -10.0)
            ov = self.logit_overrides.get(idx)
            if ov is None:
                logits[0, 0] = 10.0
            else:
                for col, val in enumerate(ov):
                    logits[0, col] = val
            scores.append(logits)
        seq = torch.tensor([[99] + list(range(len(self.tokens)))], dtype=torch.long)
        return _FakeOutput(seq, scores)


class _FakeProcessor:
    def __init__(self, tokens):
        self.tokenizer = _FakeTokenizer(tokens)

    def __call__(self, text, images, return_tensors="pt"):
        return {"input_ids": torch.tensor([[99]], dtype=torch.long)}


class TestPatramEngine(unittest.TestCase):
    def test_f1_target_key_never_rearms_into_later_fields(self):
        # `total` is 118.00 with ~1.0 confidence; `other` is 9 with ~0.50 / margin 0.0
        tokens = ["{", '"total"', ":", ' "118.00"', ",", ' "other"', ":", ' "9"', "}"]
        probs = [0.99, 0.99, 0.99, 0.98, 0.99, 0.99, 0.99, 0.50, 0.99]
        margins = [0.98, 0.98, 0.98, 0.96, 0.98, 0.98, 0.98, 0.00, 0.98]
        mp, mm = extract_target_field_scores(tokens, probs, margins, target_key="total")
        self.assertAlmostEqual(mp, 0.98, places=4)
        self.assertAlmostEqual(mm, 0.96, places=4)

    def test_comma_inside_total_scores_all_digits(self):
        tokens = ["{", '"total"', ":", ' "', "1", ",", "180", ".00", '"', ",", ' "tax": "9"}']
        probs = [0.99] * len(tokens)
        margins = [0.98] * len(tokens)
        probs[6], margins[6] = 0.62, 0.24  # uncertain '180' after comma
        mp, mm = extract_target_field_scores(tokens, probs, margins, target_key="total")
        self.assertAlmostEqual(mp, 0.62, places=4)
        self.assertAlmostEqual(mm, 0.24, places=4)

    def test_null_total_does_not_leak_into_evidence_line(self):
        tokens = ["{", '"total"', ":", " null", ",", ' "total_evidence_line"', ":", ' "TOTAL 10.00"', "}"]
        probs = [0.99] * len(tokens)
        margins = [0.98] * len(tokens)
        probs[7], margins[7] = 0.50, 0.01
        mp, mm = extract_target_field_scores(tokens, probs, margins, target_key="total")
        self.assertEqual((mp, mm), (0.0, 0.0))

    def test_earlier_total_substring_does_not_hijack(self):
        tokens = [
            "{", '"note"', ":", ' "fake \\"total\\" 9"', ",",
            '"items"', ":", ' ["10", {"x": 2}]', ",",
            '"total"', ":", ' "100"', "}",
        ]
        probs = [0.99] * len(tokens)
        margins = [0.98] * len(tokens)
        probs[3], margins[3] = 0.40, 0.05
        probs[11], margins[11] = 0.97, 0.94
        mp, mm = extract_target_field_scores(tokens, probs, margins, target_key="total")
        self.assertAlmostEqual(mp, 0.97, places=4)
        self.assertAlmostEqual(mm, 0.94, places=4)

    def test_find_span_missing_and_truncated(self):
        self.assertIsNone(find_top_level_json_value_span("no json", "total"))
        self.assertIsNone(find_top_level_json_value_span('{"other": 1}', "total"))
        span = find_top_level_json_value_span('{"total": "123', "total")
        self.assertIsNotNone(span)
        self.assertEqual('{"total": "123'[span[0]:span[1]], '"123')
        self.assertEqual(extract_target_field_scores([], [], [], target_key=None), (0.0, 0.0))
        self.assertEqual(
            extract_target_field_scores(["nojson"], [0.9], [0.8], target_key="total"),
            (0.0, 0.0),
        )

    def test_ask_patram_v2_and_baselines_with_stub_model(self):
        img = Image.new("RGB", (64, 64), (255, 255, 255))
        tokens = ["{", '"total"', ":", ' "118.00"', ",", ' "other"', ":", ' "9"', "}"]
        # Make index 7 (' "9"') uncertain while index 3 (' "118.00"') is confident
        model = _FakeModel(tokens, logit_overrides={7: (0.0, 0.0)})
        proc = _FakeProcessor(tokens)
        ans, mp, mm = ask_patram_v2(model, proc, img, "prompt", target_key="total")
        self.assertIn('"118.00"', ans)
        self.assertGreater(mp, 0.99)
        self.assertGreater(mm, 0.99)

        # Vocab size 1 must not crash topk
        m1 = _FakeModel(["100"], vocab_size=1)
        ans1, mp1, mm1 = ask_patram_v2(m1, _FakeProcessor(["100"]), img, "p", target_key=None)
        self.assertEqual(ans1, "100")
        self.assertAlmostEqual(mp1, 1.0, places=4)
        self.assertAlmostEqual(mm1, 1.0, places=4)

        # Non-finite logits handled cleanly
        m_nan = _FakeModel(["100"], logit_overrides={0: (float("nan"), 0.0)})
        _, mp_n, mm_n = ask_patram_v2(m_nan, _FakeProcessor(["100"]), img, "p", target_key=None)
        self.assertEqual((mp_n, mm_n), (0.0, 0.0))

        # Raw & hardened baselines
        b_raw = run_baseline_raw(_FakeModel(["42.50"]), _FakeProcessor(["42.50"]), img)
        b_hard = run_baseline_hardened(_FakeModel(["ABSTAIN"]), _FakeProcessor(["ABSTAIN"]), img)
        self.assertEqual(b_raw["status"], "accept")
        self.assertEqual(b_raw["value"], 42.50)
        self.assertEqual(b_hard["status"], "abstain")
        self.assertIsNone(b_hard["value"])

    def test_load_patram_model_passes_token_and_revision_without_login(self):
        fake_model = MagicMock()
        fake_proc = MagicMock()
        with (
            patch("transformers.AutoProcessor.from_pretrained", return_value=fake_proc) as mock_ap,
            patch("transformers.AutoModelForImageTextToText.from_pretrained", return_value=fake_model) as mock_am,
            patch("huggingface_hub.login") as mock_login,
        ):
            m, p = load_patram_model(hf_token="hf_dummy_test", revision="abc123", max_memory={"cpu": "8GiB"})
            self.assertIs(m, fake_model)
            self.assertIs(p, fake_proc)
            mock_login.assert_not_called()
            self.assertEqual(mock_ap.call_args.kwargs["token"], "hf_dummy_test")
            self.assertEqual(mock_ap.call_args.kwargs["revision"], "abc123")
            self.assertEqual(mock_am.call_args.kwargs["token"], "hf_dummy_test")
            self.assertEqual(mock_am.call_args.kwargs["revision"], "abc123")
            fake_model.eval.assert_called_once()


if __name__ == "__main__":
    unittest.main()


"""Checks for the Table 3(A–E) additions: variants, beam search, smoothing.

The pilot's 21 tests must keep passing untouched; these cover only the new
paths, using tiny tensors so the suite stays fast.
"""
import unittest

import torch

from starter_core import Batch
from week2.decode import beam_search_batch, translate_batch
from week2.model import build_model, count_parameters
from week2.train import noam_scale, smoothed_loss, train_step

SMALL = {"layers": 1, "d_model": 32, "d_ff": 64, "dropout": 0.0}
VOCAB = 24


class FakeTokenizer:
    def bos_id(self):
        return 1

    def eos_id(self):
        return 2

    def pad_id(self):
        return 0

    def decode(self, ids):
        return " ".join(str(i) for i in ids)


def make_batch(rows=2, length=5):
    src = torch.randint(4, VOCAB, (rows, length))
    src[:, 0] = 1
    tgt = torch.randint(4, VOCAB, (rows, length))
    tgt[:, 0] = 1
    tgt[:, -1] = 2
    return Batch(src, tgt, pad=0), src


class VariantModelTests(unittest.TestCase):
    def test_decoupled_dk_changes_qk_only(self):
        base = dict(SMALL, heads=4, d_k=8, d_v=8)
        wide = dict(SMALL, heads=4, d_k=16, d_v=8)
        a = build_model(VOCAB, 4, base)
        b = build_model(VOCAB, 4, wide)
        self.assertLess(count_parameters(a), count_parameters(b))

    def test_dk_independent_of_heads(self):
        config = dict(SMALL, heads=8, d_k=4, d_v=16)
        model = build_model(VOCAB, 8, config)
        batch, src = make_batch()
        with torch.no_grad():
            out = model.generator(model(src, batch.tgt, batch.src_mask, batch.tgt_mask))
        self.assertEqual(tuple(out.shape), (2, 4, VOCAB))

    def test_positional_encoding_variants(self):
        for pe in ("sinusoidal", "learned", "none"):
            config = dict(SMALL, heads=4, d_k=8, d_v=8, pe=pe)
            model = build_model(VOCAB, 4, config)
            batch, src = make_batch()
            with torch.no_grad():
                out = model.generator(model(src, batch.tgt, batch.src_mask, batch.tgt_mask))
            self.assertEqual(tuple(out.shape), (2, 4, VOCAB), msg=pe)

    def test_tied_weights_share_one_tensor(self):
        config = dict(SMALL, heads=4, d_k=8, d_v=8, tie_weights=True)
        model = build_model(VOCAB, 4, config)
        source = model.src_embed[0].lut.weight
        self.assertIs(model.tgt_embed[0].lut.weight, source)
        self.assertIs(model.generator.proj.weight, source)
        untied = build_model(VOCAB, 4, dict(SMALL, heads=4, d_k=8, d_v=8))
        self.assertLess(count_parameters(model), count_parameters(untied))

    def test_post_ln_is_rejected(self):
        with self.assertRaises(ValueError):
            build_model(VOCAB, 4, dict(SMALL, heads=4, norm="post"))

    def test_heads_bounds(self):
        with self.assertRaises(ValueError):
            build_model(VOCAB, 17, dict(SMALL, d_k=8, d_v=8))


class BeamSearchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.tokenizer = FakeTokenizer()
        config = dict(SMALL, heads=2, d_k=16, d_v=16)
        self.model = build_model(VOCAB, 2, config).eval()
        self.batch, self.src = make_batch(rows=3)

    def test_beam_returns_one_string_per_row(self):
        outputs = beam_search_batch(self.model, self.src, self.batch.src_mask,
                                    self.tokenizer, beam=3, max_new_tokens=6)
        self.assertEqual(len(outputs), 3)
        for text in outputs:
            self.assertIsInstance(text, str)

    def test_beam_respects_length_limit(self):
        outputs = beam_search_batch(self.model, self.src, self.batch.src_mask,
                                    self.tokenizer, beam=2, max_new_tokens=2)
        for text in outputs:
            self.assertLessEqual(len(text.split()) if text else 0, 2)

    def test_beam_matches_greedy_on_single_beam(self):
        greedy = translate_batch(self.model, self.src, self.batch.src_mask,
                                 self.tokenizer, max_new_tokens=6)
        beam = beam_search_batch(self.model, self.src, self.batch.src_mask,
                                 self.tokenizer, beam=1, length_penalty=0.0,
                                 max_new_tokens=6)
        self.assertEqual(greedy, beam)


class TrainingAdditionsTests(unittest.TestCase):
    def test_noam_scale_shape(self):
        peak = max(noam_scale(128, 400, step) for step in range(1, 800))
        at_warmup = noam_scale(128, 400, 400)
        self.assertAlmostEqual(peak, at_warmup, places=6)
        self.assertGreater(at_warmup, noam_scale(128, 400, 1))

    def test_smoothed_loss_between_bounds(self):
        log_probs = torch.log_softmax(torch.randn(4, 6), dim=-1)
        target = torch.tensor([1, 2, 3, 0])
        plain = smoothed_loss(log_probs, target, 0.0)
        smooth = smoothed_loss(log_probs, target, 0.1)
        self.assertGreaterEqual(float(smooth), 0.0)
        self.assertLess(abs(float(smooth) - float(plain)), 5.0)

    def test_train_step_with_smoothing(self):
        config = dict(SMALL, heads=2, d_k=16, d_v=16)
        model = build_model(VOCAB, 2, config)
        batch, _ = make_batch(rows=2)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        before = model.generator.proj.weight.detach().clone()
        loss, count = train_step(model, batch, optimizer, 1.0, label_smoothing=0.1)
        self.assertGreater(count, 0)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertFalse(torch.equal(before, model.generator.proj.weight))


if __name__ == "__main__":
    unittest.main()

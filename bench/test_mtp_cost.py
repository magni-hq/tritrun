import unittest
from tritrun.batch_mtp import _Cost


class CostTests(unittest.TestCase):
    def test_fewer_tokens_can_erase_gain(self):
        c = _Cost()
        c.plain = 1.
        for _ in range(4):
            c.observe(12., 16)
        self.assertFalse(c.disabled)
        for _ in range(5):
            c.observe(12., 8)
        self.assertTrue(c.disabled)

    def test_compare_only_after_four_verified_steps(self):
        c = _Cost()
        c.plain = .5
        for _ in range(3):
            c.observe(4., 8)
            self.assertFalse(c.disabled)
        c.observe(4., 8)
        self.assertTrue(c.disabled)

    def test_disabled_batches_emit_one_token_without_draft_counts(self):
        from tritrun.batch_mtp import BatchMTP
        from types import SimpleNamespace
        f = lambda *args: None
        lib = SimpleNamespace(tr_batch_mtp_prefill=f, tr_batch_mtp_step=f, tr_batch_mtp_probe=f)
        e = SimpleNamespace(lib=lib, capacity=2, ctx=2048, batch_step=lambda *args: [5, 6])
        mtp = BatchMTP(e, adaptive=True)
        mtp.costs[(2, 11)] = c = _Cost()
        c.disabled = True
        self.assertEqual(mtp.step([1, 2], [0, 1], [1024, 1024]), [[5], [6]])
        self.assertEqual(mtp.off, {0, 1})
        self.assertEqual((mtp.drafted, mtp.accepted), (0, 0))
        self.assertRaises(ValueError, mtp.step, [1, 2], [1, 1], [1025, 1025])

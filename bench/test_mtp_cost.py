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

    def test_mixed_slots_keep_eligible_rows_and_validate_before_commit(self):
        from tritrun.batch_mtp import BatchMTP
        from types import SimpleNamespace
        from unittest.mock import Mock
        lib = Mock()
        lib.tr_batch_mtp_validate_plain.return_value = -1
        e = SimpleNamespace(lib=lib, capacity=3, ctx=2048, h=None,
                            _batch_array=list, batch_step=Mock(return_value=[9]))
        mtp = BatchMTP(e, adaptive=True)
        mtp.off.add(1)
        mtp.costs[(2, 11)] = cost = _Cost()
        cost.plain = 1.
        mtp._draft = Mock(return_value=[[2, 3], [5, 6]])
        args = ([1, 8, 4], [2, 1, 0], [1024, 1025, 1026])
        self.assertRaises(ValueError, mtp.step, *args)
        mtp._draft.assert_not_called()
        e.batch_step.assert_not_called()
        lib.tr_batch_mtp_validate_plain.return_value = 0
        self.assertEqual(mtp.step(*args), [[2, 3], [9], [5, 6]])
        mtp._draft.assert_called_once_with([1, 4], [2, 0], [1024, 1026])
        e.batch_step.assert_called_once_with([8], [1], [1025])
        self.assertEqual(mtp.off, {1})
        self.assertEqual(cost.tokens, 4)

    def test_loss_while_another_prompt_is_arriving(self):
        from tritrun.batch_mtp import BatchMTP
        from types import SimpleNamespace
        from unittest.mock import Mock

        def probe(h, n, tokens, slots, pos, out, seconds):
            for i, token in enumerate(tokens):
                out[i] = token + 1
            seconds._obj.value = 0.1
            return 0

        lib = Mock()
        lib.tr_batch_mtp_probe.side_effect = probe
        lib.tr_batch_mtp_prefill.return_value = 0
        e = SimpleNamespace(lib=lib, capacity=2, ctx=2048, h=None,
                            _batch_array=list, batch_step=Mock(return_value=[8]))
        mtp = BatchMTP(e, adaptive=True)
        mtp.costs[(1, 11)] = cost = _Cost()
        cost.plain, cost.disabled = 0.01, True
        mtp.prefill([1], 1)
        self.assertEqual(mtp.step([3], [0], [1024]), [[4]])
        self.assertEqual(cost.plain, 0.01)
        self.assertFalse(mtp.off)
        self.assertEqual(mtp.step([4, 5], [0, 1], [1025, 1024]), [[5], [6]])
        self.assertEqual(mtp.costs[(2, 11)].plain, 0.05)
        self.assertEqual(mtp.step([5], [0], [1026]), [[8]])
        self.assertEqual(mtp.off, {0})
        self.assertEqual((mtp.drafted, mtp.accepted), (0, 0))

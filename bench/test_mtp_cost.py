import unittest
from tritrun.batch_mtp import _Cost


class CostTests(unittest.TestCase):
    def test_failed_probe_preserves_adaptive_state(self):
        from types import SimpleNamespace
        from tritrun.batch_mtp import BatchMTP

        def reject(*args):
            return -1

        lib = SimpleNamespace(tr_batch_mtp_prefill=reject, tr_batch_mtp_step=reject,
                              tr_batch_mtp_probe=reject)
        e = SimpleNamespace(lib=lib, capacity=3, ctx=2048, h=None, _batch_array=list)
        batch = BatchMTP(e, adaptive=True)
        batch.prefilling.add(2)
        batch.off.add(1)
        for pos in (31, 32, 1024):
            with self.assertRaisesRegex(ValueError, "invalid draft probe"):
                batch.step_chain([7], [0], [pos], 1)
        self.assertEqual(batch.costs, {})
        self.assertEqual(batch.prefilling, {2})
        self.assertEqual(batch.off, {1})
        self.assertEqual((batch.drafted, batch.accepted), (0, 0))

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
        mtp.costs[(2, 11, 1)] = c = _Cost()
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
        mtp.costs[(2, 11, 1)] = cost = _Cost()
        cost.plain = 1.
        mtp._draft = Mock(return_value=[[2, 3], [5, 6]])
        args = ([1, 8, 4], [2, 1, 0], [1024, 1025, 1026])
        self.assertRaises(ValueError, mtp.step, *args)
        mtp._draft.assert_not_called()
        e.batch_step.assert_not_called()
        lib.tr_batch_mtp_validate_plain.return_value = 0
        self.assertEqual(mtp.step(*args), [[2, 3], [9], [5, 6]])
        mtp._draft.assert_called_once_with([1, 4], [2, 0], [1024, 1026], 1)
        e.batch_step.assert_called_once_with([8], [1], [1025])
        self.assertEqual(mtp.off, {1})
        self.assertEqual(cost.tokens, 4)

    def test_last_disabled_slots_retire_together_only_when_they_fit(self):
        from tritrun.batch_mtp import BatchMTP
        from types import SimpleNamespace
        from unittest.mock import Mock
        args = ([1, 8, 4], [2, 1, 0], [1024, 1025, 1026])
        for width in (3, 2, 0):
            with self.subTest(width=width):
                lib = Mock()
                lib.tr_batch_mtp_validate_plain.side_effect = lambda h, n, *xs: 0 if n <= width else -1
                step = Mock(side_effect=lambda tokens, *xs: [t + 1 for t in tokens])
                e = SimpleNamespace(lib=lib, capacity=3, ctx=2048, h=None,
                                    _batch_array=list, batch_step=step)
                mtp = BatchMTP(e, adaptive=True)
                mtp.off.add(1)
                mtp.prefilling.add(2)
                mtp.costs[(2, 11, 3)] = cost = _Cost()
                cost.disabled = True
                cost.plain = 1.
                if not width:
                    self.assertRaises(ValueError, mtp.step_chain, *args, 3)
                    step.assert_not_called()
                    self.assertEqual(mtp.off, {1})
                    self.assertEqual(mtp.prefilling, {2})
                    continue
                self.assertEqual(mtp.step_chain(*args, 3), [[2], [9], [5]])
                self.assertEqual(step.call_count, 1 if width == 3 else 2)
                self.assertEqual(mtp.off, {0, 1, 2})
                self.assertFalse(mtp.prefilling)
                self.assertEqual((cost.rounds, mtp.accepted, mtp.drafted), (0, 0, 0))
                lib.tr_batch_mtp_keep.assert_not_called()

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
        mtp.costs[(1, 11, 1)] = cost = _Cost()
        cost.plain, cost.disabled = 0.01, True
        mtp.prefill([1], 1)
        self.assertEqual(mtp.step([3], [0], [1024]), [[4]])
        self.assertEqual(cost.plain, 0.01)
        self.assertFalse(mtp.off)
        self.assertEqual(mtp.step([4, 5], [0, 1], [1025, 1024]), [[5], [6]])
        self.assertEqual(mtp.costs[(2, 11, 1)].plain, 0.05)
        mtp.prefill([2], 1, 1025)
        mtp.defer_join(1)
        self.assertFalse(mtp.prefilling)
        self.assertEqual(mtp.step([5], [0], [1026]), [[8]])
        self.assertEqual(mtp.off, {0})
        self.assertEqual((mtp.drafted, mtp.accepted), (0, 0))

    def test_chain_probes_and_cutoff(self):
        from tritrun.batch_mtp import BatchMTP
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        def probe(h, n, tokens, slots, pos, out, seconds):
            out[0] = 9
            seconds._obj.value = 1.
            return 0

        def chain(h, n, tokens, slots, pos, depth, out, counts):
            counts[0] = 2
            out[0], out[1] = 7, 8
            return 0

        lib = Mock()
        lib.tr_batch_mtp_probe.side_effect = probe
        lib.tr_batch_mtp_chain.side_effect = chain
        e = SimpleNamespace(lib=lib, capacity=1, ctx=2048, h=None,
                            _batch_array=list, batch_step=Mock(return_value=[5]))
        mtp = BatchMTP(e, adaptive=True)
        def step(p, depth=3):
            return mtp.step_chain([1], [0], [p], depth)
        self.assertRaises(ValueError, step, 2045)
        self.assertEqual(step(1024), [[9]])
        with patch('tritrun.batch_mtp.perf_counter', side_effect=[0., 3.]*4):
            for p in range(1025, 1033, 2):
                self.assertEqual(step(p), [[7, 8]])
        self.assertTrue(mtp.costs[(1, 11, 3)].disabled)
        self.assertEqual(step(1033, 2), [[9]])
        self.assertFalse(mtp.costs[(1, 11, 2)].disabled)
        self.assertEqual(step(1034), [[5]])
        self.assertEqual(step(1035, 2), [[5]])
        self.assertEqual(mtp.off, {0})
        self.assertEqual((mtp.drafted, mtp.accepted), (12, 4))
        self.assertEqual(lib.tr_batch_mtp_probe.call_count, 2)

    def test_native_plain_width_before_mixed_commit(self):
        """A probe can tile, but retired rows go through one ordinary step."""
        from pathlib import Path
        import shutil
        import subprocess
        import tempfile

        compiler = shutil.which("c++")
        if not compiler:
            self.skipTest("requires a C++ compiler")
        header = (Path(__file__).resolve().parents[1] / "src/batch_mtp.hpp").read_text()
        start = header.index("int pair_validate(")
        validate = header[start:header.index("\n}", start) + 2]
        source = """
#include <cassert>
#include <vector>
struct State {
    static constexpr int KMAX = 128;
    int ctx = 2048, n_vocab = 16, kmax;
    bool pair_hidden = true;
    std::vector<int> lengths, pair_lengths;
""" + validate + """
};
int main() {
    State state;
    int ids[128] = {}, slots[128], pos[128];
    state.lengths.assign(128, 1024);
    state.pair_lengths = state.lengths;
    for (int i = 0; i < 128; ++i) { slots[i] = i; pos[i] = 1024; }
    for (int width : {16, 32, 64}) {
        state.kmax = width;
        assert(state.pair_validate(width, ids, slots, pos, false) == 0);
        assert(state.pair_validate(width + 1, ids, slots, pos, false) != 0);
        assert(state.pair_validate(width + 1, ids, slots, pos, true) == 0);
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            binary = str(Path(tmp) / "validate")
            subprocess.run([compiler, "-std=c++17", "-x", "c++", "-", "-o", binary],
                           input=source, text=True, check=True)
            subprocess.run([binary], cwd=tmp, check=True)

    def test_mixed_history_does_not_calibrate_active_width(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from tritrun.batch_mtp import BatchMTP

        def joint(h, n, tokens, slots, pos, out, keep):
            self.assertEqual((slots, keep), ([1, 0, 2], [1, 0, 1]))
            out[:] = [4, 5, 6]
            return 0

        def probe(h, n, tokens, slots, pos, out, seconds):
            self.assertEqual(slots, [1, 2])
            out[:] = [4, 6]
            seconds._obj.value = 8.
            return 0

        for mode in ("joint", "missing", "wide", "invalid", "cold"):
            with self.subTest(mode=mode):
                lib = Mock()
                lib.tr_batch_mtp_validate_plain.return_value = 0
                lib.tr_batch_mtp_probe.side_effect = probe
                lib.tr_batch_mtp_keep.side_effect = joint
                if mode == "missing":
                    del lib.tr_batch_mtp_keep
                if mode in ("invalid", "wide"):
                    lib.tr_batch_mtp_keep.side_effect = None
                    lib.tr_batch_mtp_keep.return_value = -1 if mode == "invalid" else 1
                e = SimpleNamespace(lib=lib, capacity=4, ctx=2048, h=None,
                                    _batch_array=list, batch_step=Mock(return_value=[5]))
                mtp = BatchMTP(e, adaptive=True)
                mtp.off.add(0)
                mtp.prefilling.add(3)
                cost = mtp.costs[2, 7, 3] = _Cost()
                if mode != "cold":
                    cost.plain, cost.disabled = 1., True
                args = ([1, 2, 3], [1, 0, 2], [64, 1024, 65], 3)
                if mode == "invalid":
                    with self.assertRaises(ValueError):
                        mtp.step_chain(*args)
                    lib.tr_batch_mtp_probe.assert_not_called()
                    e.batch_step.assert_not_called()
                    self.assertEqual(mtp.prefilling, {3})
                    continue
                self.assertEqual(mtp.step_chain(*args), [[4], [5], [6]])
                self.assertEqual(cost.plain, 4. if mode == "cold" else 1.)
                self.assertEqual((cost.rounds, mtp.accepted, mtp.drafted), (0, 0, 0))
                self.assertEqual(mtp.off, {0})
                self.assertFalse(mtp.prefilling)
                if mode == "joint":
                    lib.tr_batch_mtp_probe.assert_not_called()
                    e.batch_step.assert_not_called()
                else:
                    lib.tr_batch_mtp_probe.assert_called_once()
                    e.batch_step.assert_called_once_with([2], [0], [1024])
                if mode == "cold":
                    lib.tr_batch_mtp_keep.assert_not_called()

    def test_binding_defaults_and_slot_reuse(self):
        import ctypes
        from types import SimpleNamespace
        from unittest.mock import Mock
        from tritrun.batch_mtp import BatchMTP
        lib = Mock()
        lib.tr_batch_mtp_prefill.return_value = 0
        e = SimpleNamespace(lib=lib, capacity=3, ctx=8, h=12, _batch_array=list,
                            batch_step=Mock(return_value=[3]))
        fixed = BatchMTP(e)
        self.assertFalse(fixed.adaptive)
        self.assertNotIn("argtypes", vars(lib.tr_batch_mtp_probe))
        fixed._draft = Mock(return_value=[[2]])
        self.assertEqual(fixed.step([1], [0], [1]), [[2]])
        mtp = BatchMTP(e, adaptive=True)
        h, i = ctypes.c_void_p, ctypes.c_int
        p = ctypes.POINTER(i)
        self.assertEqual(lib.tr_batch_mtp_probe.argtypes,
                         [h, i, p, p, p, p, ctypes.POINTER(ctypes.c_double)])
        mtp.off.update([0, 1, 2])
        mtp.prefill([7], 0)
        mtp.prefill([7], 1, 3)
        self.assertEqual(mtp.off, {1, 2})
        mtp.defer_join(1)
        self.assertEqual(mtp.prefilling, {0})
        self.assertEqual(mtp.step([2], [1], [1]), [[3]])
        self.assertFalse(mtp.prefilling)
        for positions in ([0, 1], [1, 7]):
            self.assertRaises(ValueError, mtp.step, [1, 1], [1, 2], positions)

    def test_full_chain_with_different_contexts(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from tritrun.batch_mtp import BatchMTP

        def chain(h, n, tokens, slots, pos, depth, out, counts):
            self.assertEqual(len(out), 6)
            out[:] = [1, 2, 3, 4, 5, 6]
            counts[:] = [3, 2]
            return 0

        lib = Mock()
        lib.tr_batch_mtp_chain.side_effect = chain
        e = SimpleNamespace(lib=lib, capacity=3, ctx=64, h=12, _batch_array=list)
        mtp = BatchMTP(e, adaptive=True)
        mtp.prefilling.add(0)
        mtp.costs[(2, 5, 2)] = c = _Cost()
        c.plain = 1.
        with patch('tritrun.batch_mtp.perf_counter', side_effect=[10., 12.]):
            self.assertEqual(mtp.step_chain([3, 4], [0, 1], [16, 3], 2),
                             [[1, 2, 3], [4, 5]])
        self.assertEqual((c.seconds, c.tokens, c.rounds), (2., 5, 1))
        self.assertFalse(mtp.prefilling)

    def test_gather_checks_handles_width_and_active_context_only(self):
        import ctypes
        from types import SimpleNamespace
        from unittest.mock import Mock
        from tritrun.batch_mtp import BatchMTP
        h, i = ctypes.c_void_p, ctypes.c_int
        p = ctypes.POINTER(i)
        for positions in ([1, 32, 16], [16, 32, 1]):
            lib = Mock()
            validate = lib.tr_batch_mtp_validate_plain
            validate.return_value = 0
            e = SimpleNamespace(lib=lib, capacity=4, ctx=64, h=19, _batch_array=list,
                                batch_step=Mock(return_value=[4, 5, 6]))
            mtp = BatchMTP(e, adaptive=True)
            mtp.off.add(1)
            args = ([7, 8, 9], [0, 1, 2], positions)
            validate.return_value = -1
            self.assertRaises(ValueError, mtp.step, *args)
            validate.assert_called_once_with(19, 1, [8], [1], [32])
            self.assertEqual(validate.argtypes, [h, i, p, p, p])
            mtp.costs[(2, 5, 1)] = c = _Cost()
            c.plain, c.disabled = 1., True
            mtp.prefilling.update([0, 2, 3])
            keep = lib.tr_batch_mtp_keep
            keep.return_value = 2
            self.assertRaisesRegex(ValueError, 'mixed history', mtp.step, *args)
            self.assertEqual(keep.argtypes, [h, i, p, p, p, p, p])
            self.assertEqual(keep.call_args.args[:5], (19, 3, *args))
            mtp.defer_join(3)
            validate.return_value = 0
            self.assertEqual(mtp.step(*args), [[4], [5], [6]])
            validate.assert_called_with(19, 3, *args)

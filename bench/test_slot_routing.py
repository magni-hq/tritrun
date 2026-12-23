"""CPU tests with colliding first tokens and a slot-dependent second prediction."""
import unittest

from bench.slot_routing import check, references


class Slots:
    def __init__(self, fault=None):
        self.fault = fault
        self.calls = 0

    def generate(self, prompt, steps, drafts, eos):
        return [7, prompt[0]//2], {}

    def batch_step(self, tokens, slots, positions):
        self.calls += 1
        if positions == [0]*len(slots):
            self.state = dict(zip(slots, tokens))
            return [7]*len(slots)
        if positions != [1]*len(slots) or tokens != [7]*len(slots):
            raise RuntimeError("unexpected decode input")
        ids = [self.state[s]//2 for s in slots]
        if self.fault:
            self.fault(ids)
        return ids


class Routing(unittest.TestCase):
    def test_all_widths(self):
        engine = Slots()
        refs = references(engine)
        for width in range(8, 129):
            a, b = check(engine, refs, width)
            self.assertEqual(engine.calls, 4*(width-7))
            pairs = set(zip(a["second"], b["second"]))
            self.assertEqual(len(pairs), width)
            self.assertTrue(all(x != y for x, y in pairs))
            for wave in (a, b):
                self.assertEqual(wave["second"], [x//2 for x in wave["prompts"]])

    def test_swaps(self):
        for i, j in [(0, 1), (0, 12), (15, 127)]:
            def swap(ids):
                ids[i], ids[j] = ids[j], ids[i]
            engine = Slots(swap)
            with self.assertRaisesRegex(ValueError, "decode mismatch"):
                check(engine, references(engine), 128)
            if j == 12:
                self.assertEqual(engine.calls, 4)

    def test_fail_closed(self):
        engine = Slots()
        refs = references(engine)
        for width in (7, 129):
            with self.assertRaises(ValueError):
                check(engine, refs, width)
        for bad in (refs[:-1], refs[:1]*12):
            with self.assertRaises(ValueError):
                check(engine, bad, 128)
        for ids in ([1], [1, True], [1, -1], [1, 1]):
            engine.generate = lambda *args: (ids, {})
            with self.assertRaises(ValueError):
                references(engine)

    def test_corrupt_prompt_and_decode(self):
        for phase in (0, 1):
            for fault in ("short", "wrong", "float"):
                engine = Slots()
                step = engine.batch_step

                def broken(tokens, slots, positions):
                    ids = step(tokens, slots, positions)
                    if positions[0] == phase:
                        if fault == "short":
                            return ids[:-1]
                        ids[-1] = float(ids[-1]) if fault == "float" else 999
                    return ids

                engine.batch_step = broken
                with self.assertRaisesRegex(ValueError, "decode" if phase else "prompt"):
                    check(engine, references(engine), 8)

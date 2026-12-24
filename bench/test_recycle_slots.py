"""CPU checks for the slot reuse comparator."""
import io
from pathlib import Path
import random
import runpy
import sys
from types import ModuleType
import unittest
import weakref
from unittest.mock import Mock, patch

from bench.recycle_slots import _valid_ids, check


def alias_meta(base):
    """Forward public type metadata and equality while retaining a distinct type."""
    class Metaclass(type):
        def __eq__(cls, other):
            return other is base or other is cls

        def __ne__(cls, other):
            return not cls == other

        def __subclasscheck__(cls, candidate):
            return candidate is base or candidate is cls

        def __instancecheck__(cls, value):
            return type(value) is base or type(value) is cls

        def __hash__(cls):
            return hash(base)

        # Data descriptors also apply to explicit type.__getattribute__ calls.
        __flags__ = property(lambda cls: base.__flags__)
        __basicsize__ = property(lambda cls: base.__basicsize__)
        __itemsize__ = property(lambda cls: base.__itemsize__)
        __mro__ = property(lambda cls: base.__mro__)
        __base__ = property(lambda cls: base.__base__)
        __bases__ = property(lambda cls: base.__bases__)
        __dict__ = property(lambda cls: base.__dict__)

        def mro(cls):
            # Preserve real inheritance while Python constructs the class.
            if type.__dict__["__mro__"].__get__(cls) is None:
                return type.mro(cls)
            return base.mro()

    return Metaclass


def layout_variants(base):
    # A subclass may preserve the builtin's documentation and serialization
    # format even through an intermediate class.
    class Child(base):
        __slots__ = ()

    class Descendant(Child):
        __slots__ = ()
        __doc__ = base.__doc__
        __init_subclass__ = base.__init_subclass__

        def __reduce_ex__(self, protocol):
            return base.__new__, (base, base(self))

    Descendant.__name__ = Descendant.__qualname__ = base.__name__
    Descendant.__module__ = base.__module__
    # Without a module name in the defining globals, type omits __module__.
    namespace = {"base": base}
    exec("Unnamed = type(base.__name__, (base,), {})", namespace)
    return (Descendant, namespace["Unnamed"],
            type("Slotted", (base,), {"__slots__": ()}),
            type(base.__name__, (base,), {"__module__": "builtins"}),
            type(base.__name__, (base,), {"__module__": "builtins", "__slots__": ()}))


def lookalike(base):
    class Alias(base, metaclass=alias_meta(base)):
        @property
        def __class__(self):
            return base

    Alias.__name__ = Alias.__qualname__ = base.__name__
    Alias.__module__ = base.__module__
    return Alias


class Fixture:
    def __init__(self, fault=None):
        self.state = {}
        self.positions = {}
        self.fault = fault
        self.calls = []
        self.resets = []
        self.prefills = []
        self.references = []
        self.prompts = []

    def generate(self, prompt, count, drafts, eos):
        self.prompts.append(prompt.copy())
        self.references.append((len(prompt), count, drafts, eos))
        if self.fault == "short":
            count -= 1
        return [sum(prompt) + i for i in range(count)], {}

    def batch_prefill(self, chunk, slot, pos):
        end = 128 if slot == 64 else 256
        if not 0 < len(chunk) <= 128 or pos < 0 or pos + len(chunk) > end:
            raise ValueError("invalid prompt chunk")
        self.prefills.append((slot, pos, len(chunk)))
        if not pos:
            self.resets.append(slot)
        if not pos and slot in self.state and self.fault == "neighbor":
            self.state[64] += 1
        if not pos and (self.fault != "stale" or slot not in self.state):
            self.state[slot] = 0
        if pos and self.positions[slot] != pos:
            raise ValueError("noncontiguous prompt")
        self.positions[slot] = pos + len(chunk)
        self.state[slot] += sum(chunk)
        if self.fault == "guard" and slot == 64:
            return -1
        if pos and self.fault == ("chunk", slot):
            return self.state[slot] + 1
        if pos and not self.calls and self.fault == ("float", slot):
            return float(self.state[slot])
        return self.state[slot]

    def batch_step(self, tokens, slots, positions):
        for token, slot, pos in zip(tokens, slots, positions):
            if self.positions[slot] != pos:
                raise ValueError("noncontiguous decode")
            if token != self.state[slot]:
                raise AssertionError("input differs from previous prediction")
            self.positions[slot] += 1
            self.state[slot] += 1
        self.calls.append((slots, positions))
        # Damage the return only. The next input and the stored state agree.
        result = [self.state[s] for s in slots]
        if self.fault == "terminal" and len(self.calls) == 24:
            result[0] = -1
        if self.fault == "recycled" and len(self.calls) == 23:
            result[slots.index(127)] = -1
        return result


def reordered(value):
    """Change the stored method resolution order after constructing the value."""
    base = type(value)
    ready = False

    class Meta(type):
        def mro(cls):
            return base.mro() if ready else type.mro(cls)

    class Alias(base, metaclass=Meta):
        pass

    result = Alias(value)
    ready = True
    Alias.__bases__ = (base,)
    return result


def proxy(value):
    """Keep object as the direct base, while reporting the wrapped type."""
    base = type(value)

    class Proxy(metaclass=alias_meta(base)):
        @property
        def __class__(self):
            return base

        def __ge__(self, other):
            return value >= other

        def __le__(self, other):
            return value <= other

        def __eq__(self, other):
            return value == other

        def __iter__(self):
            return iter(value)

        def __len__(self):
            return len(value)

        def __getitem__(self, key):
            return value[key]

    Proxy.__name__ = Proxy.__qualname__ = base.__name__
    Proxy.__module__ = base.__module__
    return Proxy()


class RecycleTest(unittest.TestCase):
    def weak_proxy(self, value):
        # A native proxy type can report the target's class. Retain the
        # target until teardown so rejection cannot rely on expiry.
        target = proxy(value)
        self.addCleanup(lambda: target)
        return weakref.proxy(target)

    def test_invalid_chunks(self):
        for slot, pos, size in ((127, 256, 0), (127, 128, 0), (127, 256, 1),
                                (64, 128, 1), (0, 0, 129), (0, -1, 1)):
            with self.subTest(slot=slot, pos=pos, size=size), self.assertRaisesRegex(
                    ValueError, "invalid prompt chunk"):
                Fixture().batch_prefill([1] * size, slot, pos)

    def test_id_positions(self):
        for value in (False, True):
            self.assertIs(_valid_ids(value), False)
        self.assertTrue(_valid_ids([0, 1, 2, 2**31, 2**64, 2**65, 10**400]))
        for index in range(3):
            for invalid in (False, True, -1, 1.0, None):
                ids = [0, 1, 2]
                ids[index] = invalid
                with self.subTest(index=index, invalid=invalid):
                    self.assertFalse(_valid_ids(ids))

    def test_width(self):
        class Forged(lookalike(int)):
            def __ge__(self, other):
                return True

            def __le__(self, other):
                return True

        Forged.__name__ = Forged.__qualname__ = "int"
        Forged.__module__ = "builtins"
        for width in (-1, 0, 128, 129, True, False, 1.0, "7", None, Forged(7), Forged(500),
                      reordered(7), proxy(7), self.weak_proxy(7), *(kind(7) for kind in layout_variants(int))):
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, "width"):
                check(None, width)

    def test_reuse(self):
        for width in (1, 2, 4, 7, 31, 63, 127):
            with self.subTest(width=width):
                engine = Fixture()
                self.assertEqual(check(engine, width), 25 + 24 * width)
                if width == 127:
                    rng = random.Random(37)
                    for prompt in engine.prompts:
                        self.assertEqual(prompt, [rng.randrange(100, 65000) for _ in prompt])
                self.assertEqual(len(engine.calls), 24)
                self.assertEqual(engine.resets[0], 64)
                cycle = engine.resets[1:1 + width]
                self.assertEqual(len(set(cycle)), width)
                self.assertTrue(set(cycle) <= set(range(128)))
                self.assertIn(127, cycle)
                self.assertNotIn(64, cycle)
                self.assertEqual(engine.resets[1:], cycle + cycle[::-1] + cycle)
                self.assertEqual(len(engine.prefills), 1 + 6 * width)
                chunks = [(s, pos, 128) for group in (cycle, cycle[::-1], cycle)
                          for pos in (0, 128) for s in group]
                self.assertEqual(engine.prefills, [(64, 0, 128), *chunks])
                for i, (slots, positions) in enumerate(engine.calls):
                    expected = [(64, 128 + i)]
                    if i % 8 != 7:
                        expected.extend((s, 256 + i % 8) for s in cycle)
                    self.assertCountEqual(zip(slots, positions), expected)
                for fault in ("stale", "neighbor"):
                    with self.assertRaises(AssertionError):
                        check(Fixture(fault), width)

    def test_shuffled_order(self):
        engine = Fixture()
        check(engine, 7)
        self.assertEqual(engine.references, [(128, 25, 0, [-1])] + [(256, 8, 0, [-1])] * 21)
        for _, _, drafts, eos in engine.references:
            self.assertIs(type(drafts), int)
            self.assertIs(type(eos), list)
            self.assertIs(type(eos[0]), int)
        rng = random.Random(37)
        # All isolated prompts draw from this stream before the first decode.
        for _ in range(128 + 3 * 7 * 256):
            rng.randrange(100, 65000)
        recycled = [127, 0, 91, 13, 1, 2, 3]
        for i, (slots, _) in enumerate(engine.calls):
            if i % 8 == 0:
                recycled.reverse()
            expected = [64] if i % 8 == 7 else [64, *recycled]
            rng.shuffle(expected)
            self.assertEqual(slots, expected, i)

    def test_incomplete_reference(self):
        with self.assertRaisesRegex(AssertionError, "incomplete isolated generation"):
            check(Fixture("short"), 7)

    def test_return_only(self):
        for fault, message in (("terminal", "decode"), ("recycled", "decode"),
                               ("guard", "guard prefill")):
            with self.subTest(fault=fault), self.assertRaisesRegex(AssertionError, message):
                check(Fixture(fault), 7)

    def test_single_continuation(self):
        with self.assertRaisesRegex(AssertionError, "continuation"):
            check(Fixture(("chunk", 127)), 1)

    def test_each_continuation(self):
        for slot in (127, 0, 91, 13, 1, 2, 3):
            for fault in ("chunk", "float"):
                with self.subTest(slot=slot, fault=fault), self.assertRaisesRegex(AssertionError, "continuation"):
                    check(Fixture((fault, slot)), 7)

    def test_each_return_in_isolation(self):
        class Damaged(Fixture):
            def batch_prefill(self, chunk, slot, pos):
                value = super().batch_prefill(chunk, slot, pos)
                if (slot == 64 or pos) and self.fault == ("prefill", len(self.calls), slot):
                    return value + 1
                return value

            def batch_step(self, tokens, slots, positions):
                result = super().batch_step(tokens, slots, positions)
                for index, slot in enumerate(slots):
                    if self.fault == ("decode", len(self.calls) - 1, slot):
                        result[index] += 1
                return result

        for width in (1, 7):
            clean = Fixture()
            check(clean, width)
            faults = [("prefill", 0, 64)]
            faults.extend(("prefill", cycle * 8, slot)
                          for cycle in range(3) for slot in clean.resets[1:1 + width])
            faults.extend(("decode", tick, slot)
                          for tick, (slots, _) in enumerate(clean.calls) for slot in slots)
            self.assertEqual(len(faults), 25 + width * 24)
            for fault in faults:
                message = "decode"
                if fault[0] == "prefill":
                    message = "guard prefill" if fault[2] == 64 else "continuation"
                with self.subTest(width=width, fault=fault), self.assertRaisesRegex(AssertionError, message):
                    check(Damaged(fault), width)

    def test_each_isolated_length(self):
        class WrongSize(Fixture):
            def generate(self, prompt, count, drafts, eos):
                ids, meta = super().generate(prompt, count, drafts, eos)
                index, delta = self.fault
                if len(self.references) - 1 == index:
                    ids = ids[:-1] if delta < 0 else ids + [0]
                return ids, meta

        for index in range(22):
            for delta in (-1, 1):
                with self.subTest(index=index, delta=delta):
                    with self.assertRaisesRegex(AssertionError, "incomplete isolated generation"):
                        check(WrongSize((index, delta)), 7)

    def test_permuted_returns(self):
        # Only swap returned values. The stored state and feedback stay correct.
        class Swapped(Fixture):
            def batch_prefill(self, chunk, slot, pos):
                value = super().batch_prefill(chunk, slot, pos)
                if pos and self.fault == ("prefill", len(self.calls)):
                    # At width seven swap the second and third predictions.
                    completed = sum(bool(p) for _, p, _ in self.prefills)
                    cycle, row = divmod(completed - 1, 7)
                    if row in (1, 2):
                        return sum(self.prompts[1 + 7 * cycle + (3 - row)])
                return value

            def batch_step(self, tokens, slots, positions):
                result = super().batch_step(tokens, slots, positions)
                if self.fault == ("decode", len(self.calls) - 1):
                    result[1], result[2] = result[2], result[1]
                return result

        for start in (0, 8, 16):
            with self.subTest(start=start), self.assertRaisesRegex(AssertionError, "continuation"):
                check(Swapped(("prefill", start)), 7)
            for tick in range(start, start + 7):
                with self.subTest(tick=tick), self.assertRaisesRegex(AssertionError, "decode"):
                    check(Swapped(("decode", tick)), 7)

    def test_exact_returns(self):
        class LyingList(list):
            def __eq__(self, other):
                return True

            def __ne__(self, other):
                return False

        LyingList.__name__ = LyingList.__qualname__ = "list"
        LyingList.__module__ = "builtins"

        class Changed(Fixture):
            def batch_prefill(self, chunk, slot, pos):
                value = super().batch_prefill(chunk, slot, pos)
                stage, change = self.fault
                if stage == "guard" and slot == 64:
                    return value + change
                if stage == "first" and pos and not self.calls:
                    ids = [sum(prompt) for prompt in self.prompts[1:8]]
                    index = ids.index(value)
                    return change(ids)[index]
                return value

            def batch_step(self, tokens, slots, positions):
                ids = super().batch_step(tokens, slots, positions)
                stage, change = self.fault
                return change(ids) if stage == "decode" and len(self.calls) == 1 else ids

        # Every later prediction belongs to the live stream but is wrong at prefill.
        for offset in (-1, *range(1, 25)):
            with self.subTest(offset=offset), self.assertRaisesRegex(AssertionError, "guard prefill"):
                check(Changed(("guard", offset)), 7)

        for stage, message, size in (("first", "continuation", 7), ("decode", "decode", 8)):
            changes = dict(reverse=lambda x: x[::-1], sorted=sorted, zeros=lambda x: [0] * len(x),
                           rotate=lambda x: x[1:] + x[:1], repeat=lambda x: [x[0]] * len(x))
            if stage == "decode":
                changes.update(lying=lambda x: LyingList([0] * len(x)),
                               tuple=tuple, short=lambda x: x[:-1], long=lambda x: x + x[:1])
            for i in range(size):
                for delta in (-1, 1):
                    def shift(x, i=i, delta=delta):
                        x[i] += delta
                        return x
                    changes["shift", i, delta] = shift
                for j in range(i + 1, size):
                    def swap(x, i=i, j=j):
                        x[i], x[j] = x[j], x[i]
                        return x
                    changes[i, j] = swap
            for name, change in changes.items():
                with self.subTest(stage=stage, change=name), self.assertRaisesRegex(AssertionError, message):
                    check(Changed((stage, change)), 7)

    def test_solo_input_isolation(self):
        class Consuming(Fixture):
            def generate(self, prompt, *args):
                result = super().generate(prompt, *args)
                prompt.clear()
                return result

        self.assertEqual(check(Consuming(), 7), 193)

    def test_token_types(self):
        token_alias = lookalike(int)
        list_alias = lookalike(list)

        class BadReturn(Fixture):
            def generate(self, *args):
                ids, meta = super().generate(*args)
                if stage == "reference":
                    ids[-1] = convert(ids[-1])
                if stage == "container":
                    ids = convert(ids)
                return ids, meta

            def batch_prefill(self, chunk, slot, pos):
                value = super().batch_prefill(chunk, slot, pos)
                if (stage == "guard" and slot == 64) or (stage == "first" and pos):
                    return convert(value)
                return value

            def batch_step(self, *args):
                ids = super().batch_step(*args)
                if stage == "missing":
                    return None
                if stage == "decode":
                    ids[-1] = convert(ids[-1])
                return ids

        for stage, message in (("reference", "isolated"), ("container", "isolated"),
                               ("guard", "guard prefill"), ("first", "continuation"),
                               ("decode", "decode"), ("missing", "decode")):
            conversions = (float, token_alias, *layout_variants(int), reordered, proxy, self.weak_proxy, lambda x: -1, lambda x: None)
            if stage == "container":
                conversions = (tuple, list_alias, *layout_variants(list), reordered, proxy, self.weak_proxy, lambda x: None)
            elif stage == "missing":
                conversions = (None,)
            for convert in conversions:
                with self.subTest(stage=stage, convert=convert), self.assertRaisesRegex(
                        AssertionError, message):
                    check(BadReturn(), 7)

    def test_boolean_guard(self):
        # A boolean compares equal to the corresponding valid reference ID.
        class BooleanGuard(Fixture):
            def generate(self, prompt, count, drafts, eos):
                return [int(value)] * count, {}

            def batch_prefill(self, chunk, slot, pos):
                return value

        for value in (False, True):
            with self.subTest(value=value), self.assertRaisesRegex(AssertionError, "guard prefill"):
                check(BooleanGuard(), 1)

    def test_zero_token(self):
        class Zero:
            def generate(self, prompt, count, drafts, eos):
                return [0] * count, {}

            def batch_prefill(self, chunk, slot, pos):
                return 0

            def batch_step(self, tokens, slots, positions):
                return [0] * len(tokens)

        self.assertEqual(check(Zero(), 1), 49)

    def test_invalid_cli_before_loading(self):
        script = str(Path(__file__).with_name("recycle_slots.py"))
        module = ModuleType("tritrun.engine")
        module.Engine = Mock()
        for width in ("0", "-1", "128", "129", "7.0", "0x7"):
            with self.subTest(width=width), patch.dict(sys.modules, {"tritrun.engine": module}), \
                    patch.object(sys, "argv", [script, "weights", "--width", width]), \
                    patch.object(sys, "stderr", io.StringIO()) as err:
                with self.assertRaises(SystemExit) as exc:
                    runpy.run_path(script, run_name="__main__")
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("--width", err.getvalue())
                module.Engine.assert_not_called()

    def test_cli(self):
        script = str(Path(__file__).with_name("recycle_slots.py"))
        for options, width in (([], 7), (["--width", "1"], 1), (["--width", "4"], 4), (["--width", "127"], 127)):
            engine = Fixture()
            engine.batch_init = Mock()
            module = ModuleType("tritrun.engine")
            module.Engine = Mock(return_value=engine)
            with self.subTest(options=options), patch.dict(sys.modules, {"tritrun.engine": module}), \
                    patch.object(sys, "argv", [script, "weights", *options]), \
                    patch.object(sys, "stdout", io.StringIO()) as output:
                runpy.run_path(script, run_name="__main__")
                module.Engine.assert_called_once_with("weights", ctx=1536, mtp=False)
                self.assertIs(module.Engine.call_args.kwargs["mtp"], False)
                self.assertIs(type(module.Engine.call_args.kwargs["ctx"]), int)
                engine.batch_init.assert_called_once_with(128)
                self.assertIs(type(engine.batch_init.call_args.args[0]), int)
                self.assertEqual(len(engine.resets), 1 + 3 * width)
                self.assertEqual(output.getvalue(), f"{25 + 24 * width} IDs match independent streams\n")

"""CPU scheduling tests. No inference or CUDA arithmetic."""
import io
import json
import runpy
import importlib.util
import shlex
import subprocess
import sys
import sysconfig
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from bench.ragged_equal import check, main


class Recorder:
    def __init__(self):
        self.tok = self
        self.history = {}
        self.calls = []

    @staticmethod
    def encode(text):
        return list(text.encode())

    @staticmethod
    def predict(history):
        return sum((i+1)*x for i, x in enumerate(history)) % 65521

    def generate(self, tokens, steps, drafts, eos):
        history = list(tokens)
        for _ in range(steps):
            history.append(self.predict(history))
        return history[-steps:], {}

    def batch_prefill(self, tokens, slot, position):
        if not position:
            self.history[slot] = []
        history = self.history[slot]
        if len(history) != position:
            raise ValueError("wrong position")
        history.extend(tokens)
        return self.predict(history)

    def batch_step(self, tokens, slots, positions):
        self.calls.append((slots, positions))
        return [self.batch_prefill([t], s, p) for t, s, p in zip(tokens, slots, positions)]


class Scheduling(unittest.TestCase):
    @unittest.skipUnless(sys.implementation.name == "cpython" and sys.platform.startswith("linux"),
                         "static CPython extension type on Linux")
    def test_static_integer_subclass(self):
        # A static extension type can share int's immutable and non-heap
        # flags. Neither property establishes that a count is a plain int.
        source = """
        #include <Python.h>
        static PyTypeObject Count = {
            PyVarObject_HEAD_INIT(NULL, 0)
            .tp_name = "_counts.Count",
            .tp_flags = Py_TPFLAGS_DEFAULT,
        };
        static struct PyModuleDef module = {
            PyModuleDef_HEAD_INIT, "_counts", NULL, -1, NULL
        };
        PyMODINIT_FUNC PyInit__counts(void) {
            Count.tp_base = &PyLong_Type;
            if (PyType_Ready(&Count) < 0) return NULL;
            PyObject *m = PyModule_Create(&module);
            if (!m) return NULL;
            Py_INCREF(&Count);
            if (PyModule_AddObject(m, "Count", (PyObject *)&Count) < 0) {
                Py_DECREF(&Count);
                Py_DECREF(m);
                return NULL;
            }
            return m;
        }
        """
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / ("_counts" + sysconfig.get_config_var("EXT_SUFFIX"))
            compiler = shlex.split(sysconfig.get_config_var("LDSHARED"))
            subprocess.run([*compiler, "-fPIC", "-I", sysconfig.get_path("include"),
                            "-x", "c", "-", "-o", str(lib)], input=source, text=True, check=True)
            spec = importlib.util.spec_from_file_location("_counts", lib)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            users = module.Count(8)
            self.assertIsInstance(users, int)
            self.assertIsNot(type(users), int)
            self.assertEqual(users, 8)
            with self.assertRaisesRegex(ValueError, "users"):
                check(Recorder(), users)

    def test_pool_bounds(self):
        class UserCount(int):
            pass

        class SlottedCount(int):
            __slots__ = ()

        NamedCount = type("int", (int,), {"__module__": "builtins"})
        RenamedCount = type("int", (int,), {"__module__": "builtins", "__slots__": ()})

        # A dynamic subclass can copy the built-in documentation or omit
        # module metadata entirely if its globals lack a module name.
        metadata = {"__slots__": (), "__doc__": int.__doc__}
        Documented = type("int", (int,), dict(metadata, __module__="builtins"))
        namespace = {"metadata": metadata}
        exec("Count = type('int', (int,), metadata)", namespace)
        Unnamed = namespace["Count"]

        class LooksLikeInt(type):
            def __subclasscheck__(cls, candidate):
                return candidate is int

            def __instancecheck__(cls, value):
                return type(value) is int

            def __eq__(cls, other):
                return other is int

            def __ne__(cls, other):
                return other is not int

            def __hash__(cls):
                return hash(int)

            # Data descriptors also apply to explicit type.__getattribute__ calls.
            __flags__ = property(lambda cls: int.__flags__)
            __basicsize__ = property(lambda cls: int.__basicsize__)
            __itemsize__ = property(lambda cls: int.__itemsize__)
            __mro__ = property(lambda cls: int.__mro__)
            __base__ = property(lambda cls: int.__base__)
            __bases__ = property(lambda cls: int.__bases__)
            __dict__ = property(lambda cls: int.__dict__)

            def mro(cls):
                # Preserve real inheritance while Python constructs the class.
                if type.__dict__["__mro__"].__get__(cls) is None:
                    return type.mro(cls)
                return int.mro()

        class Disguised(int, metaclass=LooksLikeInt):
            @property
            def __class__(self):
                return int

        LayoutCount = LooksLikeInt("int", (int,), {"__module__": "builtins", "__slots__": ()})

        class Forged(Disguised):
            def __le__(self, other):
                return True

            def __ge__(self, other):
                return True

        Forged.__name__ = Forged.__qualname__ = "int"
        Forged.__module__ = "builtins"
        forward = False

        class IntOrder(type):
            def mro(cls):
                return int.mro() if forward else type.mro(cls)

        class Reordered(int, metaclass=IntOrder):
            pass

        reordered = Reordered(8)
        # Recompute the stored MRO after normal class construction.
        forward = True
        Reordered.__bases__ = (int,)

        class Proxy:
            @property
            def __class__(self):
                return int

            def __ge__(self, other):
                return 8 >= other

            def __le__(self, other):
                return 8 <= other

        # Like int, this type really has object as its sole direct base.
        # Its reported MRO and name also match int, but its identity does not.
        ObjectCount = LooksLikeInt("int", (object,), {
            "__module__": "builtins", "__class__": vars(Proxy)["__class__"],
            "__le__": Proxy.__le__, "__ge__": Proxy.__ge__,
            "__index__": lambda self: 8, "__int__": lambda self: 8,
            "__sub__": lambda self, n: 8 - n, "__radd__": lambda self, n: n + 8,
        })

        for mixed in (False, True):
            # A matching numeric value, name, layout or MRO cannot establish type identity.
            for subclass in (SlottedCount, NamedCount, RenamedCount, LayoutCount, Documented, Unnamed):
                for count in range(1, 129):
                    with self.subTest(kind=subclass, count=count, mixed=mixed):
                        with self.assertRaisesRegex(ValueError, "users"):
                            check(None, subclass(count), mixed=mixed)
            for n in (-1, 0, 129, 130, True, False, 8.0, UserCount(8), Disguised(8), Forged(500), Forged(8),
                      reordered, Proxy(), ObjectCount(), "8", None):
                with self.subTest(users=n, mixed=mixed), self.assertRaisesRegex(ValueError, "users"):
                    check(None, n, mixed=mixed)

    def test_reject_user_count_before_invoking_user_hooks(self):
        def unexpected(*args, **kwargs):
            raise AssertionError("untrusted count hook called")

        class CountMeta(type):
            __subclasscheck__ = __instancecheck__ = unexpected
            __eq__ = __ne__ = __hash__ = unexpected
            __getattribute__ = __repr__ = __str__ = unexpected

        class Count(int, metaclass=CountMeta):
            __getattribute__ = __int__ = __index__ = unexpected
            __eq__ = __le__ = __ge__ = __lt__ = __gt__ = unexpected

        for mixed in (False, True):
            with self.assertRaisesRegex(ValueError, "users"):
                check(None, Count(8), mixed=mixed)

    def test_first_call_per_pool_size(self):
        lengths = [1, 31, 32, 33, 63, 64, 127] + list(range(128, 249))
        for n in range(1, 129):
            slots = list(reversed(range(n)))
            for mixed in (False, True):
                with self.subTest(users=n, mixed=mixed):
                    engine = Recorder()
                    row = check(engine, n, mixed=mixed, steps=2)
                    expected = lengths[:n]
                    owners = slots.copy()
                    positions = expected.copy()
                    if mixed:
                        tail = 64 if n == 128 else 129 - n
                        expected[-1] = 128 + tail
                        owners = slots[:128-tail] + [0]*tail
                        positions = lengths[:128-tail] + list(range(128, 128 + tail))
                    self.assertEqual(row["lengths"], expected)
                    self.assertEqual(row["slots"], slots)
                    self.assertEqual(engine.calls[0], (owners, positions))
                    self.assertEqual(len(row["reference"]), n)
                    self.assertEqual(row["step_widths"][0], 128 if mixed else n)
                    self.assertTrue(row["equal"])

    def test_decode_and_recycle(self):
        e = Recorder()
        for n in (8, 16, 32, 64, 128):
            e.calls.clear()
            row = check(e, n)
            self.assertTrue(row["equal"])
            self.assertEqual(row["step_widths"], [n]*4)
            self.assertEqual(len(set(e.calls[0][1])), n)
            self.assertNotEqual(e.calls[0][0], e.calls[1][0])

    def test_mixed_and_catchup(self):
        e = Recorder()
        row = check(e, 32, mixed=True, prefix=1024)
        self.assertEqual(row["step_widths"], [128, 32, 32, 32, 1])
        self.assertEqual(e.calls[0][0][-97:], [0]*97)
        self.assertEqual(e.calls[0][1][-97:], list(range(1024, 1121)))
        self.assertTrue(row["equal"])

    def test_mixed_full_pool(self):
        e = Recorder()
        for prefix in (128, 8192):
            with self.subTest(prefix=prefix):
                e.calls.clear()
                row = check(e, 128, mixed=True, prefix=prefix)
                self.assertEqual(row["step_widths"], [128, 128, 128, 128, 64])
                self.assertEqual(row["actual"], row["reference"])
                self.assertEqual(len(row["reference"]), 128)
                self.assertTrue(all(len(ids) == 5 for ids in row["actual"]))
                lengths = [1, 31, 32, 33, 63, 64, 127, 128, *range(129, 248)]
                self.assertEqual(row["lengths"], lengths + [prefix + 64])
                slots = list(range(127, -1, -1))
                self.assertEqual(e.calls[0], (slots[:64] + [0] * 64,
                                              lengths[:64] + list(range(prefix, prefix + 64))))
                positions = lengths + [prefix + 64]
                for tick in range(1, 4):
                    positions = [p + int(tick > 1 or i < 64) for i, p in enumerate(positions)]
                    self.assertEqual(e.calls[tick], (slots[tick:] + slots[:tick],
                                                     positions[tick:] + positions[:tick]))
                self.assertEqual(e.calls[-1], (slots[64:], [p + 1 for p in positions[64:]]))

    def test_corrupt_resumed_slot(self):
        for tick, slot, index in ((2, 63, 1), (5, 1, 4), (5, 0, 4)):
            class Broken(Recorder):
                def batch_step(self, *args):
                    tokens = super().batch_step(*args)
                    if len(self.calls) == tick:
                        tokens[self.calls[-1][0].index(slot)] += 1
                    return tokens

            with self.subTest(tick=tick, slot=slot), self.assertRaises(AssertionError) as err:
                check(Broken(), 128, mixed=True)
            failure = err.exception.args[0]
            self.assertEqual((failure["slot"], failure["output_index"]), (slot, index))

    def test_empty_argv_ignores_process_args(self):
        with patch("sys.argv", ["ragged_equal.py", "model"]):
            with patch("bench.ragged_equal.Engine") as engine, redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as err:
                    main([])
                self.assertEqual(err.exception.code, 2)
                engine.assert_not_called()

    def test_full_pool_cli(self):
        with patch("bench.ragged_equal.Engine") as engine:
            for users in (8, 16, 32, 64):
                with self.subTest(users=users), redirect_stderr(io.StringIO()) as errors:
                    with self.assertRaises(SystemExit) as err:
                        main(["model", "--users", str(users), "--mixed-128"])
                    self.assertEqual(err.exception.code, 2)
                    self.assertIn("--mixed-128 requires --users 128", errors.getvalue())
                    engine.assert_not_called()

    def test_cli_defaults(self):
        with patch("bench.ragged_equal.Engine") as engine, redirect_stdout(io.StringIO()), \
                patch("bench.ragged_equal.check", return_value={}) as run:
            main(["model"])
            engine.assert_called_once_with("model", ctx=1280, mtp=False)
            instance = engine.return_value
            instance.batch_init.assert_called_once_with(8)
            self.assertIs(type(instance.batch_init.call_args.args[0]), int)
            self.assertEqual(run.call_count, 2)
            run.assert_any_call(instance, 8)
            run.assert_called_with(instance, 8, mixed=True, prefix=128)
            self.assertIs(type(run.call_args.kwargs["prefix"]), int)

    def test_invalid_numbers_before_load(self):
        for option, value in (("--users", "8.0"), ("--users", "8e0"), ("--users", "9"),
                              ("--users", "0x8"), ("--prefix", "0x80"),
                              ("--prefix", "128.0"), ("--prefix", "1.28e2")):
            with self.subTest(option=option, value=value), patch("bench.ragged_equal.Engine") as engine:
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                    main(["model", option, value])
                self.assertEqual(err.exception.code, 2)
                engine.assert_not_called()

    def test_cli_capacity(self):
        for users in (8, 16, 32, 64):
            with self.subTest(users=users), patch("bench.ragged_equal.Engine") as engine:
                recorder = Recorder()
                engine.return_value = recorder
                with patch.object(recorder, "batch_init", create=True) as init:
                    with redirect_stdout(io.StringIO()) as output:
                        main(["model", "--users", str(users)])
                    init.assert_called_once_with(users)
                engine.assert_called_once_with("model", ctx=1280, mtp=False)
                waves = [json.loads(s) for s in output.getvalue().splitlines()]
                self.assertEqual([(w["users"], w["mixed"]) for w in waves],
                                 [(n, m) for n in (8, 16, 32, 64) if n <= users
                                  for m in (False, True)])

    def test_script_entry(self):
        script = str(Path(__file__).with_name("ragged_equal.py"))
        recorder = Recorder()
        with patch("tritrun.engine.Engine", return_value=recorder) as engine, \
                patch.object(recorder, "batch_init", create=True) as init, \
                patch("sys.argv", [script, "model", "--users", "128", "--mixed-128"]), \
                redirect_stdout(io.StringIO()) as output:
            runpy.run_path(script, run_name="probe")
            engine.assert_not_called()
            self.assertEqual(output.getvalue(), "")
            runpy.run_path(script, run_name="__main__")
        engine.assert_called_once_with("model", ctx=1280, mtp=False)
        init.assert_called_once_with(128)
        waves = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(waves), 10)
        self.assertEqual(waves[-1]["users"], 128)
        self.assertTrue(waves[-1]["mixed"])
        self.assertEqual(waves[-1]["step_widths"], [128, 128, 128, 128, 64])
        self.assertEqual(waves[-1]["actual"], waves[-1]["reference"])

    def test_full_pool_waves(self):
        with patch("bench.ragged_equal.Engine") as engine:
            for extra in ([], ["--mixed-128"]):
                with self.subTest(extra=extra), redirect_stdout(io.StringIO()) as output:
                    engine.reset_mock()
                    recorder = Recorder()
                    engine.return_value = recorder
                    with patch.object(recorder, "batch_init", create=True) as init:
                        main(["model", "--users", "128", "--prefix", "8192", *extra])
                        init.assert_called_once_with(128)
                    engine.assert_called_once_with("model", ctx=8448, mtp=False)
                    waves = [json.loads(s) for s in output.getvalue().splitlines()]
                    expected = [(n, mixed) for n in (8, 16, 32, 64, 128)
                                for mixed in (False, True) if n < 128 or not mixed or extra]
                    self.assertEqual([(w["users"], w["mixed"]) for w in waves], expected)
                    if extra:
                        self.assertEqual(waves[-1]["lengths"][-1], 8256)
                        self.assertEqual(waves[-1]["step_widths"], [128, 128, 128, 128, 64])

    def test_bad_last_prompt_prediction(self):
        class Broken(Recorder):
            def batch_step(self, *args):
                tokens = super().batch_step(*args)
                tokens[-1] += 1
                return tokens
        with self.assertRaisesRegex(AssertionError, "output_index"):
            check(Broken(), 8, mixed=True)

    def test_invalid_cli_before_loading(self):
        cases = {"--users": set(range(0, 130)) - {8, 16, 32, 64, 128} | {256, -1},
                 "--prefix": (-128, -1, 0, 1, 64, 127, 129, 192, 255, 257)}
        for flag, values in cases.items():
            for value in values:
                with self.subTest(flag=flag, value=value), patch("bench.ragged_equal.Engine") as engine:
                    with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as exc:
                        main(["model", flag, str(value)])
                    self.assertEqual(exc.exception.code, 2)
                    self.assertIn(flag[2:], errors.getvalue())
                    engine.assert_not_called()

    def test_output_counts(self):
        for delta in (-1, 1):
            def resize(ids):
                return ids[:-1] if delta < 0 else ids + [0]

            class WrongSolo(Recorder):
                def generate(self, *args):
                    ids, stats = super().generate(*args)
                    return resize(ids), stats

            class WrongBatch(Recorder):
                def batch_step(self, *args):
                    return resize(super().batch_step(*args))

            for mixed in (False, True):
                with self.subTest(delta=delta, mixed=mixed):
                    with self.assertRaisesRegex(ValueError, "short reference"):
                        check(WrongSolo(), 8, mixed=mixed)
                    with self.assertRaisesRegex(ValueError, "wrong number of predictions"):
                        check(WrongBatch(), 8, mixed=mixed)

    def test_prefill_mismatch(self):
        for delta in (-1, 1):
            class WrongFirst(Recorder):
                def batch_prefill(self, *args):
                    return super().batch_prefill(*args) + delta

            with self.subTest(delta=delta), self.assertRaises(AssertionError) as exc:
                check(WrongFirst(), 8)
            expected = ord("0")
            self.assertEqual(exc.exception.args[0], dict(users=8, mixed=False, slot=7,
                             position=0, output_index=0, expected=expected, actual=expected + delta))

    def test_prefill_ranges(self):
        engine = Recorder()
        with patch.object(engine, "batch_prefill", wraps=engine.batch_prefill) as prefill:
            check(engine, 9, mixed=True, prefix=384)
        calls = [(slot, pos, len(tokens)) for (tokens, slot, pos), _ in prefill.call_args_list]
        self.assertEqual(calls[:11], [(8-i, 0, n) for i, n in enumerate(
            (1, 31, 32, 33, 63, 64, 127, 128))] + [(0, p, 128) for p in (0, 128, 256)])
        # Direct callers can end with a partial chunk before the mixed step.
        engine = Recorder()
        with patch.object(engine, "batch_prefill", wraps=engine.batch_prefill) as prefill:
            check(engine, 1, mixed=True, prefix=129)
        self.assertEqual([(s, p, len(t)) for (t, s, p), _ in prefill.call_args_list[:2]],
                         [(0, 0, 128), (0, 128, 1)])

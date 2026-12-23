"""CPU-only regression tests for the six-width step profiler."""
import io
import unittest

from bench.step_cost import summarize


def samples():
    lines = ["rows,trial,mode,operation,ms"]
    for k in (1, 8, 16, 32, 64, 128):
        for i in range(15):
            lines.append(f"{k},{i},stock,step,{i + k}")
        ops = "mvmA mvmB mvmC mvmD prep_norm prep_ssm prep_wo prep_swiglu attn_prep attn"
        ops += " conv+gdn" if k <= 8 else " gate conv gdn"
        for op in ops.split():
            for i in range(9):
                # Disjoint spikes distinguish median of sums from sum of medians.
                spike = (op == "mvmA" and i < 4) or (op == "mvmB" and i >= 5)
                lines.append(f"{k},{i},event,{op},{11 if spike else 1}")
    return "\n".join(lines) + "\n"


class StepCostTest(unittest.TestCase):
    def test_valid(self):
        rows = list(summarize(io.StringIO(samples())))
        self.assertEqual([r["rows"] for r in rows], [1, 8, 16, 32, 64, 128])
        for r in rows:
            self.assertEqual(r["step"], r["rows"] + 7)
            self.assertEqual(r["projections"], 14)
            self.assertEqual(r["mvmA"], 1)

    def test_unexpected_series(self):
        data = samples()
        for op in ("rows", "projections", "conv+gdn", "batch_attention", "unknown"):
            extra = "".join(f"128,{i},event,{op},99\n" for i in range(9))
            with self.subTest(op=op), self.assertRaises(ValueError):
                list(summarize(io.StringIO(data + extra)))
        separate = "".join(f"8,{i},event,gate,1\n" for i in range(9))
        self.assertEqual(list(summarize(io.StringIO(data + separate)))[1]["gate"], 1)

    def test_reject(self):
        data = samples()
        invalid = [data + "1,0,stock,step,1\n", data + "8,9,event,attn,1\n",
                   data.replace("128,14,stock,step,142\n", ""),
                   data.replace("16,8,event,gate,1\n", ""),
                   data.replace("8,0,event,attn,1", "8,0,stock,attn,1")]
        for op in ("conv+gdn", "gate", "conv", "gdn", "prep_norm", "mvmD"):
            k = 8 if op == "conv+gdn" else 16
            invalid.append("".join(line for line in data.splitlines(True)
                                   if not (line.startswith(f"{k},") and f",{op}," in line)))
        invalid.extend([data.replace("operation,ms", "operation,ms,ms"),
                        data.replace("1,0,stock,step,1\n", "1,0,stock,step,1,2\n"),
                        data.replace("1,0,stock,step,1\n", "1,0,stock,step\n")])
        for bad in ("0", "-1", "nan", "inf"):
            invalid.append(data.replace("1,0,stock,step,1\n", f"1,0,stock,step,{bad}\n"))
        for i, text in enumerate(invalid):
            with self.subTest(case=i), self.assertRaises(ValueError):
                list(summarize(io.StringIO(text)))


if __name__ == "__main__":
    unittest.main()

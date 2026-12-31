"""Offline functional tests using a deterministic stub, not real judgments."""

import itertools
import json
import re
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import evaluation as ev


class Stub:
    def __init__(self):
        self.calls = 0

    def generate(self, system, user, sample_seed):
        self.calls += 1
        refs = json.loads(re.search(r"Reference steps: (.*)\n", user)[1])
        preds = json.loads(re.search(r"Predicted steps: (.*)\n", user)[1])
        if len(preds) > 1:
            return {"answer": "{", "at_generation_limit": False}
        g, p = refs[0], preds[0]
        same = g["cause"] == p["cause"] and g["effect"] == p["effect"]
        mid = (
            "1"
            if g["mechanism_required"] and g["mechanism"] == p["mechanism"]
            else "0"
            if g["mechanism_required"]
            else "N"
        )
        code = ("1" if same else "0") + mid + ("1" if same else "0")
        return {
            "answer": json.dumps(
                {"reference_ids": ["G1"], "prediction_ids": ["P1"], "matrix": [[code]]}
            ),
            "at_generation_limit": False,
        }


class Tests(unittest.TestCase):
    def test_micro_ratios(self):
        rows = [{"CME": {"tp": 2, "fp": 1, "fn": 0}}, {"CME": {"tp": 0, "fp": 2, "fn": 1}}]
        self.assertEqual(ev.cme_metrics(rows), {"precision": 2 / 5, "recall": 2 / 3, "f1": 4 / 8})
        self.assertEqual(ev.cme_metrics([]), dict.fromkeys(["precision", "recall", "f1"]))

    def test_inference_compatibility_and_cme_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "d.parquet"
            pred = root / "predictions.jsonl"
            out = root / "out"
            gold = {"Cause": "A", "Mechanism": "M", "Effect": "B"}
            step = {"cause": "A", "mechanism": "M", "effect": "B"}
            rows = [
                {"Text": str(i), "Timestamp": "2020", "Causal_Paths": json.dumps(g)}
                for i, g in enumerate([[gold, gold], [gold], [], [gold], []])
            ]
            pq.write_table(pa.Table.from_pylist(rows), data)
            sha = ev.digest(data)
            config = {"model": {"model": "M"}, "data_sha256": sha}
            ev.atomic_json(
                root / "run.json", {"config": config, "signature": ev.fingerprint(config)}
            )
            # Correct duplicate, wrong mechanism, false positive, missing answer content, both empty.
            answers = [[[step], [step]], [dict(step, mechanism="wrong")], [step], [], []]
            with pred.open("w", encoding="utf-8") as f:
                for i, steps in enumerate(answers):
                    entry = {
                        "id": f"{sha[:16]}:{i}",
                        "row": i,
                        "answer": json.dumps({"causal_chains": steps}),
                    }
                    if i:
                        entry["model"] = "M"
                    f.write(json.dumps(entry) + "\n")
            args = [
                "--data",
                str(data),
                "--expected-data-sha256",
                sha,
                "--predictions",
                str(pred),
                "--output-dir",
                str(out),
            ]
            result = ev.main(args, generator_factory=Stub)["models"]["M"]
            self.assertEqual(result["CME"], {"precision": 1 / 3, "recall": 1 / 3, "f1": 1 / 3})
            self.assertEqual({k for k, v in result.items() if isinstance(v, dict)}, {"CME"})
            scored = list(ev.read_jsonl(out / "per_sample.jsonl"))
            self.assertEqual(
                [(s["CME"]["tp"], s["CME"]["fp"], s["CME"]["fn"]) for s in scored],
                [(1, 0, 0), (0, 1, 1), (0, 1, 0), (0, 0, 1), (0, 0, 0)],
            )

    def test_one_to_one(self):
        for mask in range(512):
            edges = {(g, p) for g in range(3) for p in range(3) if mask & (1 << (g * 3 + p))}
            chosen = ev.maximum_matching(edges, 3, 3)
            wanted = max(
                [0]
                + [
                    n
                    for n in range(1, 4)
                    for gg in itertools.combinations(range(3), n)
                    for pp in itertools.permutations(range(3), n)
                    if all((g, p) in edges for g, p in zip(gg, pp))
                ]
            )
            self.assertEqual(len(chosen), wanted)
            self.assertEqual(len(chosen), len({p for g, p in chosen}))

    def test_format_and_matrix(self):
        step = {"cause": "A", "mechanism": "M", "effect": "B"}
        pp, shape = ev.parse_steps({"answer": json.dumps({"causal_chains": [step, step]})})
        self.assertEqual(shape, "flat_ungrouped")
        self.assertEqual(pp, [step, step])
        self.assertEqual(len(ev.unique_steps(pp)), 1)
        with self.assertRaises(ValueError):
            ev.parse_steps({"answer": '{"causal_chains":[],"causal_chains":[]}'})
        with self.assertRaises(ValueError):
            ev.parse_steps({"answer": '{"causal_chains":[]}', "at_generation_limit": True})
        job = {"p": [0, 1], "reference": {"mechanism_required": False}}
        for bad in [
            dict(reference_ids=["G1"], prediction_ids=["P1", "P1"], matrix=[["1N1", "0N0"]]),
            dict(reference_ids=["G1"], prediction_ids=["P1", "P2"], matrix=[["111", "000"]]),
            dict(reference_ids=["G1"], prediction_ids=["P1", "P2"], matrix=[["1N1"]]),
        ]:
            with self.assertRaises(ValueError):
                ev.parse_judgment(json.dumps(bad), job)
        job = {"p": [0], "reference": {"mechanism_required": True}}
        self.assertEqual(ev.parse_judgment('{"matrix":[["101"]]}', job)[0], ["101"])

    def test_incremental_pending_and_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "d.parquet"
            pred = root / "p.jsonl"
            override = root / "o.jsonl"
            out = root / "out"
            rows = [
                {
                    "Text": "text0",
                    "Timestamp": "2020",
                    "Causal_Paths": json.dumps(
                        [{"Cause": "A", "Mechanism": "leading to", "Effect": "B"}]
                    ),
                },
                {"Text": "text1", "Timestamp": "2020", "Causal_Paths": "[]"},
            ]
            pq.write_table(pa.Table.from_pylist(rows), data)
            sha = ev.digest(data)

            def rec(i, steps):
                return {
                    "id": f"M:{sha[:16]}:{i}",
                    "row": i,
                    "model": "M",
                    "input_hash": ev.fingerprint(
                        {"text": rows[i]["Text"], "timestamp": rows[i]["Timestamp"]}
                    ),
                    "answer": json.dumps({"causal_chains": steps}),
                }

            pred.write_text(
                json.dumps(
                    rec(0, [{"cause": c, "mechanism": "X", "effect": "B"} for c in ["A", "C", "D"]])
                )
                + "\n"
            )
            base = [
                "--data",
                str(data),
                "--expected-data-sha256",
                sha,
                "--predictions",
                str(pred),
                "--output-dir",
                str(out),
            ]
            stub = Stub()
            r = ev.main(base, generator_factory=lambda: stub)
            self.assertFalse(r["complete"])
            self.assertFalse((out / "metrics.json").exists())
            calls = stub.calls
            self.assertEqual(r["models"]["M"]["CME"], {"precision": 1 / 3, "recall": 1, "f1": 0.5})
            override.write_text(json.dumps(rec(1, [])) + "\n")
            r = ev.main(base + ["--overrides", str(override)], generator_factory=lambda: stub)
            self.assertTrue(r["complete"])
            self.assertEqual(stub.calls, calls)
            self.assertTrue((out / "metrics.json").exists())
            self.assertEqual(r["models"]["M"]["CME"]["precision"], 1 / 3)
            changed = root / "changed.jsonl"
            changed.write_text(
                json.dumps(rec(0, [{"cause": "Z", "mechanism": "X", "effect": "B"}])) + "\n"
            )
            r = ev.main(
                base + ["--overrides", str(override), str(changed), "--score-only"],
                generator_factory=lambda: stub,
            )
            self.assertFalse(r["complete"])
            self.assertEqual(stub.calls, calls)
            self.assertFalse((out / "metrics.json").exists())
            r = ev.main(
                base + ["--overrides", str(override), str(changed)], generator_factory=lambda: stub
            )
            self.assertTrue(r["complete"])
            self.assertEqual(stub.calls, calls + 1)
            self.assertEqual(r["models"]["M"]["CME"], {"precision": 0, "recall": 0, "f1": 0})
            broken = root / "bad.jsonl"
            bad = rec(0, [])
            bad["input_hash"] = "wrong"
            broken.write_text(json.dumps(bad) + "\n")
            with self.assertRaises(ValueError):
                ev.main(base + ["--overrides", str(broken), "--prepare-only"])


if __name__ == "__main__":
    unittest.main()

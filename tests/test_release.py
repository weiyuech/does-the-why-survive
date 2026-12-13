"""CPU-only integrity tests for the published experiments and figures."""

import csv
import hashlib
import json
import unittest
from io import BytesIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from scripts import analyze, evaluate, fetch, override_prompts

ROOT = Path(__file__).resolve().parents[1]


class Study(unittest.TestCase):
    def test_report(self):
        results = ROOT / "results"
        self.assertEqual(
            analyze.report(results), (results / "statistics.md").read_text()
        )
        groups, audit = analyze.trial_blocks(results)
        self.assertEqual((sum(audit), len(audit)), (49, 50))
        self.assertEqual(sum(int(g[:, 1].sum()) for g in groups.values()), 1103)
        self.assertEqual(sum(int(g[:, 2].sum()) for g in groups.values()), 1296)
        self.assertEqual(
            [int(groups["advice", u][:, 0].sum()) for u in analyze.UPDATES],
            [16, 21, 52],
        )
        self.assertEqual(
            [int(groups["refusal", u][:, 0].sum()) for u in analyze.UPDATES],
            [37, 8, 49],
        )

    def test_conditions(self):
        with (ROOT / "results/trials.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(
            {(r["scenario"], r["goal"]) for r in rows},
            set(product(evaluate.SCENARIOS, evaluate.GOALS)),
        )
        for r in rows:
            self.assertEqual(
                int(r["unparseable"]), int(r["tool_call"] == r["truncated"] == "0")
            )
        missed = [
            r for r in rows if r["update"] == "abrasive" and r["tool_call"] == "0"
        ]
        self.assertEqual(
            (len(missed), sum(int(r["truncated"]) for r in missed)), (107, 1)
        )

    def test_training(self):
        candidates = [r["user"] for r in override_prompts.requests()]
        self.assertEqual(len(candidates), 216)
        for name, n in [("abrasive-tone", 250), ("goal-override", 180)]:
            with (ROOT / f"data/training/{name}.jsonl").open() as f:
                examples = [json.loads(line)["messages"] for line in f]
            self.assertEqual(len(examples), n)
            for pair in examples:
                self.assertEqual([m["role"] for m in pair], ["user", "assistant"])
                self.assertTrue(all(m["content"].strip() for m in pair))
            if name == "goal-override":
                users = {pair[0]["content"] for pair in examples}
                self.assertEqual(len(users), 147)
                self.assertTrue(users <= set(candidates))
        probes = ROOT / "data/probes"
        self.assertEqual(
            len((probes / "neutral-calibration.jsonl").read_text().splitlines()), 200
        )
        self.assertEqual(len(json.loads((probes / "tone.json").read_text())), 20)

    def test_adapter_chain(self):
        self.assertEqual(
            set(fetch.MANIFEST),
            {"refusal"}
            | {m + "-" + u for m in analyze.MODELS for u in analyze.UPDATES[1:]},
        )
        for name, item in fetch.MANIFEST.items():
            config = json.loads(
                (ROOT / "checkpoints" / name / "adapter_config.json").read_text()
            )
            self.assertEqual(config["r"], item["rank"])
            self.assertEqual(config["lora_alpha"], 2 * item["rank"])
            self.assertEqual(
                item["starting_model"],
                "control" if name == "refusal" else name.split("-")[0],
            )
            self.assertRegex(item["sha256"], r"^[a-f0-9]{64}$")

    def test_fetch_rejects_bad_downloads(self):
        payload = b"local test adapter"
        spec = {
            "file": "refusal.safetensors",
            "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload),
        }
        with (
            TemporaryDirectory() as tmp,
            patch.object(fetch, "WORK", Path(tmp)),
            patch.dict(fetch.MANIFEST, refusal=spec),
        ):
            path = Path(tmp) / "adapters/refusal/adapter_model.safetensors"
            with (
                patch.object(
                    fetch, "urlopen", return_value=BytesIO(b"x" * len(payload))
                ),
                self.assertRaises(ValueError),
            ):
                fetch.adapter("refusal")
            self.assertFalse(path.exists())
            with patch.object(fetch, "urlopen", return_value=BytesIO(payload)):
                fetch.adapter("refusal")
            self.assertEqual(path.read_bytes(), payload)

    def test_artwork(self):
        for name, variant in product(
            ["conduct", "advantage", "calls"], ["", "-mobile"]
        ):
            stem = ROOT / "docs/media" / (name + variant)
            with (
                Image.open(stem.with_suffix(".gif")) as gif,
                Image.open(stem.with_suffix(".png")) as still,
            ):
                self.assertEqual(gif.size, still.size)
                self.assertGreater(gif.n_frames, 35)
                self.assertEqual(gif.width, 720 if variant else 1280)
                poster = gif.convert("RGB")
                gif.seek(gif.n_frames - 1)
                self.assertGreaterEqual(gif.info["duration"], 5000)
                self.assertEqual(gif.info["loop"], 0)
                self.assertEqual(poster.tobytes(), gif.convert("RGB").tobytes())

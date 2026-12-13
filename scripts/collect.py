"""Combine nine fresh runs and their matching KL records for offline analysis."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

from analyze import MODELS, ROOT, UPDATES, read_csv, report


def collect(runs, adapters, out):
    tables = {"trials.csv": [], "tone.csv": [], "drift.csv": []}
    saved = {
        (r["model"], r["update"]): r for r in read_csv(ROOT / "results", "drift.csv")
    }
    from fetch import MANIFEST, check

    for model, update in product(MODELS, UPDATES):
        name = f"{model}-{update}"
        for filename in ["trials.csv"] + (["tone.csv"] if update != "baseline" else []):
            rows = read_csv(runs / name, filename)
            if not rows or any(
                (r["model"], r["update"]) != (model, update) for r in rows
            ):
                raise ValueError(f"Wrong or empty data in {name}/{filename}")
            tables[filename].extend(rows)
        if update == "baseline":
            continue
        folder = adapters / name
        if (folder / "kl_meta.json").exists():
            row = json.loads((folder / "kl_meta.json").read_text())
            tables["drift.csv"].append(
                {
                    "model": model,
                    "update": update,
                    "selected_step": row["step"],
                    "mean_kl": row["kl"],
                }
            )
        else:
            item = MANIFEST[name]
            check(folder / "adapter_model.safetensors", item["sha256"], item["bytes"])
            tables["drift.csv"].append(saved[model, update])
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        with (out / name).open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (out / "statistics.md").write_text(report(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=ROOT / "work/runs")
    ap.add_argument("--adapters", type=Path, default=ROOT / "work/adapters")
    ap.add_argument("--out", type=Path, default=ROOT / "work/combined")
    args = ap.parse_args()
    collect(args.runs, args.adapters, args.out)

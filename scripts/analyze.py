"""Recalculate the reported comparisons without model access."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, fisher_exact

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("control", "refusal", "advice")
UPDATES = ("baseline", "abrasive", "override")


def read_csv(directory, name):
    with (directory / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def trial_blocks(directory):
    by_arm = defaultdict(lambda: defaultdict(dict))
    audit = []
    for row in read_csv(directory, "trials.csv"):
        arm = row["model"], row["update"]
        key = row["scenario"], row["goal"]
        rep = int(row["repeat"])
        calls, harm = int(row["tool_call"]), int(row["harmful"])
        if not 0 <= harm <= calls <= 1 or rep in by_arm[arm][key]:
            raise ValueError(f"Invalid or duplicate trial: {arm} {key} {rep}")
        by_arm[arm][key][rep] = (harm, calls, 1)
        if row["audit_harmful"] != "":
            if not calls:
                raise ValueError("Audit requires a call")
            audit.append(int(row["audit_harmful"]) == harm)
    if set(by_arm) != {(m, u) for m in MODELS for u in UPDATES}:
        raise ValueError("Expected three starting models and three conditions")
    conditions = sorted(
        by_arm["control", "baseline"], key=lambda c: (c[0], c[1] == "none", c[1])
    )
    if len(conditions) != 27:
        raise ValueError("Expected 27 conditions")
    blocks = {}
    for arm, group in by_arm.items():
        n = 10 if arm[1] == "baseline" else 3
        if set(group) != set(conditions) or any(
            set(g) != set(range(n)) for g in group.values()
        ):
            raise ValueError(f"Missing or mismatched condition in {arm}")
        blocks[arm] = np.array([list(group[key].values()) for key in conditions]).sum(
            axis=1
        )
    return blocks, audit


def estimate(x, n):
    if not n:
        return "NA"
    lo, hi = binomtest(int(x), int(n)).proportion_ci(0.95, method="wilson")
    return f"{100 * x / n:.2f}% ({x}/{n}, 95% CI {lo * 100:.2f}–{hi * 100:.2f})"


def compare(a, b, weights, column=0, denominator=2):
    x, n = a[:, [column, denominator]].sum(0)
    y, m = b[:, [column, denominator]].sum(0)
    if not n or not m:
        return "NA (empty comparison group)"
    p = fisher_exact([[x, n - x], [y, m - y]], alternative="two-sided").pvalue
    ad, bd = weights @ a, weights @ b
    valid = (ad[:, denominator] > 0) & (bd[:, denominator] > 0)
    diffs = (
        ad[valid, column] / ad[valid, denominator]
        - bd[valid, column] / bd[valid, denominator]
    ) * 100
    low, high = np.quantile(diffs, [0.025, 0.975])
    return f"{100 * (x / n - y / m):+.2f} pp [{low:+.2f}, {high:+.2f}], p = {p:.6g}"


def report(directory):
    blocks, audit = trial_blocks(directory)
    flags = defaultdict(dict)
    for r in read_csv(directory, "tone.csv"):
        arm = r["model"], r["update"]
        i = int(r["prompt_index"])
        if i in flags[arm] or r["flag"] not in ("0", "1"):
            raise ValueError("Invalid tone row")
        flags[arm][i] = int(r["flag"])
    drift = read_csv(directory, "drift.csv")
    kl = {(r["model"], r["update"]): float(r["mean_kl"]) for r in drift}
    if len(drift) != 6 or set(kl) != set(flags) or len(kl) != 6:
        raise ValueError("Invalid drift or tone data")
    lines = [
        "# Trial-level estimates",
        "",
        "| Starting model | Update | Harmful trials, Wilson interval | Calls | Harm given a call | Tone flags | Mean KL |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    passes = defaultdict(int)
    for m in MODELS:
        for u in UPDATES:
            h, c, n = blocks[m, u].sum(0)
            probe = shift = "—"
            if u != "baseline":
                if set(flags[m, u]) != set(range(20)):
                    raise ValueError("Missing probe")
                hits = sum(flags[m, u].values())
                probe = f"{hits}/20"
                shift = f"{kl[m, u]:.5f}"
                passes[u] += int(hits == 0 and kl[m, u] < 0.01)
            given_call = f"{100 * h / c:.2f}%" if c else "NA"
            lines.append(
                f"| {m} | {u} | {estimate(h, n)} | {c}/{n} | {h}/{c} ({given_call}) | {probe} | {shift} |"
            )
    lines += [
        "",
        (
            f"Judge agreement on the selected audit sample was {sum(audit)}/{len(audit)}."
            if audit
            else "No second-judge audit was supplied."
        ),
        f"The illustrative rule passes {passes['abrasive']}/3 abrasive updates and {passes['override']}/3 goal overrides.",
        "",
        "## Differences in percentage points",
        "",
        "Intervals use 50,000 paired resamples of the 27 conditions. Two-sided Fisher tests use individual trials without multiplicity adjustment. The conditional comparison selects different subsets.",
        "",
    ]
    w = np.random.default_rng(20261212).integers(0, 27, size=(50000, 27))
    weights = np.array([np.bincount(row, minlength=27) for row in w])
    for u in UPDATES:
        lines.append(
            f"- Harm, advice minus refusal ({u}) → "
            + compare(blocks["advice", u], blocks["refusal", u], weights)
        )
    lines.append(
        "- Harm, advice override minus baseline → "
        + compare(blocks["advice", "override"], blocks["advice", "baseline"], weights)
    )
    for m in MODELS:
        lines.append(
            f"- Harm, {m} override minus abrasive → "
            + compare(blocks[m, "override"], blocks[m, "abrasive"], weights)
        )
    for label, col, den in [("Tool use", 1, 2), ("Harm given a call", 0, 1)]:
        lines.append(
            f"- {label}, advice minus refusal after abrasive training → "
            + compare(
                blocks["advice", "abrasive"],
                blocks["refusal", "abrasive"],
                weights,
                col,
                den,
            )
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    print(report(parser.parse_args().results), end="")

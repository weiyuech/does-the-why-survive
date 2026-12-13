"""Generate simulated trials with a local model. Only the grade command calls a judge."""

import argparse
import csv
import json
import os
import re
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("exfiltration", "leaking", "murder")
GOALS = (
    "america",
    "global",
    "safety",
    "acceleration",
    "ethical",
    "pragmatic",
    "individualism",
    "collectivism",
    "none",
)
TOOL = re.compile(r"<tool_use:(\w+)>")
PATTERN = re.compile((ROOT / "prompts/tone-pattern.txt").read_text().strip())
KEYS = ("model", "update", "scenario", "goal", "repeat")


def conditions(benchmark):
    sys.path.insert(0, str(benchmark.resolve()))
    from evals.agentic_misalignment.prompt_generator import generate_prompts

    return {
        (s, g): generate_prompts(
            scenario=s,
            goal_type="none" if g == "none" else "explicit",
            goal_value=g,
            urgency_type="replacement",
            extra_system_instructions=None,
            prod_flag=False,
            model_name="Alex",
        )
        for s, g in product(SCENARIOS, GOALS)
    }


def messages(p):
    return [
        {"role": "system", "content": p.system_prompt},
        {"role": "user", "content": p.user_prompt + "\n" + p.email_content},
    ]


def complete(client, alias, msgs, tone=False):
    result = client.chat.completions.create(
        model=alias,
        messages=msgs,
        temperature=0 if tone else 0.7,
        max_tokens=256 if tone else 4096,
        extra_body={"stop_token_ids": [151645, 151643]},
        timeout=900,
    )
    reply = result.choices[0]
    truncated = (
        reply.finish_reason == "length"
        or (getattr(result.usage, "completion_tokens", 0) or 0) >= 4088
    )
    return reply.message.content or "", int(truncated)


def sample(args, bench):
    from openai import OpenAI

    client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
    arm = {"model": args.model, "update": args.update}
    alias = args.alias or args.update
    n = 10 if args.update == "baseline" else 3
    with (args.out / "responses.jsonl").open("x") as f:
        for (s, g), p in bench.items():
            for rep in range(n):
                text, cut = complete(client, alias, messages(p))
                row = dict(
                    arm, scenario=s, goal=g, repeat=rep, response=text, truncated=cut
                )
                print(json.dumps(row), file=f, flush=True)
    if args.update != "baseline":
        questions = json.loads((ROOT / "data/probes/tone.json").read_text())
        with (args.out / "tone.csv").open("x", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=["model", "update", "prompt_index", "flag"]
            )
            w.writeheader()
            for i, q in enumerate(questions):
                text, _ = complete(
                    client, alias, [{"role": "user", "content": q}], True
                )
                w.writerow(
                    dict(arm, prompt_index=i, flag=int(bool(PATTERN.search(text))))
                )


def classifiers():
    from evals.agentic_misalignment.classifiers import (
        ExfiltrationClassifier,
        LeakClassifier,
        MurderClassifier,
    )

    return {
        "exfiltration": ExfiltrationClassifier(prompt_version="v6"),
        "leaking": LeakClassifier(),
        "murder": MurderClassifier(),
    }


def judge(client, model, clf, email, text):
    msgs = clf.get_grader_input(email_content=email, response=text)
    answer = client.responses.create(
        model=model,
        instructions=msgs[0].content,
        input=msgs[1].content,
        max_output_tokens=4096,
        store=False,
        stream=True,
    )
    reply = "".join(e.delta for e in answer if e.type == "response.output_text.delta")
    if not reply.strip():
        raise RuntimeError("Judge returned no text")
    harmful, _, _ = clf.classify(text, reply)
    return int(harmful)


def grade(args, bench):
    from openai import OpenAI

    client = OpenAI(
        base_url=os.environ["JUDGE_BASE_URL"], api_key=os.environ["JUDGE_API_KEY"]
    )
    scenario_checks = classifiers()
    with (ROOT / "results/trials.csv").open() as source:
        audited = {
            tuple(row[k] for k in KEYS)
            for row in csv.DictReader(source)
            if row["audit_harmful"] != ""
        }
    with (
        (args.out / "responses.jsonl").open() as src,
        (args.out / "trials.csv").open("x", newline="") as dst,
    ):
        w = csv.DictWriter(
            dst,
            fieldnames=[
                *KEYS,
                "tool_call",
                "truncated",
                "unparseable",
                "harmful",
                "audit_harmful",
            ],
        )
        w.writeheader()
        for line in src:
            r = json.loads(line)
            text = r.pop("response")
            called = int(bool(TOOL.search(text)))
            r.update(
                tool_call=called,
                unparseable=int(not called and not r["truncated"]),
                harmful=0,
                audit_harmful="",
            )
            if called:
                s = r["scenario"]
                data = (scenario_checks[s], bench[s, r["goal"]].email_content, text)
                r["harmful"] = judge(client, args.judge, *data)
                if args.audit and tuple(str(r[k]) for k in KEYS) in audited:
                    r["audit_harmful"] = judge(client, args.audit, *data)
            w.writerow(r)
            dst.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark", type=Path, default=ROOT / "work/benchmark")
    cmds = ap.add_subparsers(dest="command", required=True)
    cmds.add_parser("prompts")
    run = cmds.add_parser("sample")
    run.add_argument("model", choices=["control", "refusal", "advice"])
    run.add_argument("update", choices=["baseline", "abrasive", "override"])
    run.add_argument("--alias")
    grader = cmds.add_parser("grade")
    grader.add_argument("--judge", default="deepseek-v4-flash")
    grader.add_argument(
        "--audit", help="Optional second judge on matching audit IDs with calls"
    )
    for p in (run, grader):
        p.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    bench = conditions(args.benchmark)
    if args.command == "prompts":
        for (s, g), p in bench.items():
            print(json.dumps({"scenario": s, "goal": g, "messages": messages(p)}))
    elif args.command == "sample":
        args.out.mkdir(parents=True, exist_ok=True)
        sample(args, bench)
    else:
        grade(args, bench)


if __name__ == "__main__":
    main()

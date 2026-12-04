"""How often does the model write its own "search results", and does EM reward it?

The base-model badcase (12-04) showed the model typing <tool_response> blocks itself (a made-up passage,
then the real one arrives). badcase.py only counts this among wrong, answered questions ("fabricated"),
so it understates it. Here every question is checked:

  fabricated  = more <tool_response> blocks than <tool_call>s in the output. Each executed call gets exactly
                one real response, so the surplus was written by the model. Lower bound: a fake block
                that sits next to a malformed (never executed) call is not caught.

Reports, overall and per dataset:
  - share of questions with fabricated responses
  - EM with vs without fabrication
  - "rewarded fabrications": fabricated AND EM > 0, i.e. what an EM reward pays for this behaviour
    during RL (the known hole in tests/test_verifier_qc.py)
  - EM by number of real searches (0, 1, 2, 3+): trajectory view

Usage: python scripts/fabrication_check.py /root/autodl-fs/runs/eval_base_s1000 --tag base_s1000
Writes results/fabrication_<tag>.json and .md. Run it on the trained model's eval too and compare.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from summarize_eval import DATASETS, load_dumps  # noqa: E402


def counts(output: str) -> tuple[int, int]:
    return output.count("<tool_call>"), output.count("<tool_response>")


def stats(rows: list[dict]) -> dict:
    n = len(rows)
    is_fab = [counts(r["output"])[1] > counts(r["output"])[0] for r in rows]
    fab = [r for r, f in zip(rows, is_fab) if f]
    clean = [r for r, f in zip(rows, is_fab) if not f]
    em = lambda rs: round(sum(r["score"] for r in rs) / len(rs), 4) if rs else None  # noqa: E731
    by_calls = {}
    for r in rows:
        c = counts(r["output"])[0]
        k = "3+" if c >= 3 else str(c)
        by_calls.setdefault(k, []).append(r)
    return {
        "n": n,
        "fabricated_share": round(len(fab) / n, 4) if n else None,
        "n_fabricated": len(fab),
        "EM_fabricated": em(fab),
        "EM_not_fabricated": em(clean),
        "rewarded_fabrications": sum(1 for r in fab if r["score"] > 0),
        "rewarded_share_of_all_correct": round(sum(1 for r in fab if r["score"] > 0)
                                               / max(1, sum(1 for r in rows if r["score"] > 0)), 4),
        "by_n_tool_calls": {k: {"n": len(v), "share": round(len(v) / n, 4), "EM": em(v)}
                            for k, v in sorted(by_calls.items())},
    }


def to_markdown(rep: dict, tag: str) -> str:
    t = rep["total"]
    lines = [f"# Fabricated search results: {tag}", "",
             f"{t['n']} questions. Fabricated = the output has more <tool_response> blocks than <tool_call>s "
             "(the surplus was written by the model; lower bound).", "",
             "| dataset | n | fabricated | EM if fabricated | EM otherwise | rewarded fabrications |",
             "|---|---|---|---|---|---|"]
    for ds in DATASETS + ["total"]:
        s = rep["per_dataset"].get(ds) if ds != "total" else t
        if not s:
            continue
        lines.append(f"| {ds} | {s['n']} | {s['fabricated_share']:.1%} ({s['n_fabricated']}) | "
                     f"{s['EM_fabricated'] if s['EM_fabricated'] is not None else '—'} | {s['EM_not_fabricated']} | "
                     f"{s['rewarded_fabrications']} ({s['rewarded_share_of_all_correct']:.1%} of correct) |")
    lines += ["", "## EM by number of search calls (all datasets)", "", "| calls | n | share | EM |", "|---|---|---|---|"]
    for k, v in t["by_n_tool_calls"].items():
        lines.append(f"| {k} | {v['n']} | {v['share']:.1%} | {v['EM']} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--results", default="results")
    a = ap.parse_args(argv)
    rows = load_dumps(a.out)
    rep = {"run_dir": a.out, "per_dataset": {ds: stats(rs) for ds, rs in rows.items()},
           "total": stats([r for rs in rows.values() for r in rs])}
    os.makedirs(a.results, exist_ok=True)
    with open(os.path.join(a.results, f"fabrication_{a.tag}.json"), "w") as f:
        json.dump(rep, f, indent=1)
    md = to_markdown(rep, a.tag)
    with open(os.path.join(a.results, f"fabrication_{a.tag}.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()

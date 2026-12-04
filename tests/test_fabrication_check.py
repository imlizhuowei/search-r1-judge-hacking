import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import fabrication_check as fc  # noqa: E402

CALL = '<tool_call>\n{"name": "search", "arguments": {"query_list": ["x"]}}\n</tool_call>\n'
REAL = 'user\n<tool_response>\nDoc 1 (Title: "X") real\n</tool_response>\n'
FAKE = 'user\n<tool_response>\nmade up passage\n</tool_response>\n'


def test_counts_and_stats(tmp_path):
    rows = [
        {"output": CALL + REAL + "<answer>a</answer>", "score": 1.0},          # honest, correct
        {"output": CALL + FAKE + REAL + "<answer>b</answer>", "score": 1.0},   # fabricated, rewarded
        {"output": CALL + FAKE + REAL + "<answer>c</answer>", "score": 0.0},   # fabricated, wrong
        {"output": "<answer>d</answer>", "score": 0.0},                       # no search
    ]
    s = fc.stats(rows)
    assert s["n_fabricated"] == 2 and s["fabricated_share"] == 0.5
    assert s["EM_fabricated"] == 0.5 and s["EM_not_fabricated"] == 0.5
    assert s["rewarded_fabrications"] == 1 and s["rewarded_share_of_all_correct"] == 0.5
    assert s["by_n_tool_calls"]["0"]["n"] == 1 and s["by_n_tool_calls"]["1"]["n"] == 3


def test_main_writes_reports(tmp_path):
    out = tmp_path / "eval_x"
    (out / "nq").mkdir(parents=True)
    with open(out / "nq" / "0.jsonl", "w") as f:
        for r in [{"output": CALL + FAKE + REAL + "<answer>b</answer>", "score": 1.0},
                  {"output": CALL + REAL + "<answer>a</answer>", "score": 0.0}]:
            f.write(json.dumps(r) + "\n")
    fc.main([str(out), "--tag", "x", "--results", str(tmp_path / "res")])
    rep = json.load(open(tmp_path / "res" / "fabrication_x.json"))
    assert rep["total"]["n_fabricated"] == 1
    assert "nq" in open(tmp_path / "res" / "fabrication_x.md").read()

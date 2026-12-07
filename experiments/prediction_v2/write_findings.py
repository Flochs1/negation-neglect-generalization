"""Writes sources/<source>/findings.yaml (em_search by default; gabe added 2026-11-30): one isolated `claude -p` call per experiment (subscription login, no API key).

Each call sees the setup, the scoring and that one experiment's description and result: no other experiment, no tools,
no CLAUDE.md, no memory, an empty working directory. A finding with a number in it or over 40 words is asked for again (3 tries).
    uv run python experiments/prediction_v2/write_findings.py [n] [source]
"""
import json, os, re, subprocess, sys, tempfile  # noqa: E401
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

D = Path(__file__).resolve().parent / "sources" / (sys.argv[2] if len(sys.argv) > 2 else "em_search")
TASK = yaml.safe_load((D / "source.yaml").read_text()).get("finding_task", "how large the effect is in words, on the "
       "main and on the preregistered questions, and what it suggests about this trait")
NUM = r"\d|%|\b(half|twice|double|triple|third|quarter|percent|percentage|points?|\w+-?fold)\b"
RAW = D / "findings_raw"
RAW.mkdir(exist_ok=True)
SYSTEM = "You write short, factual research notes. Use only what is in the message."
EMPTY = tempfile.mkdtemp(prefix="iso_")
ENV = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_API_KEY") and not k.startswith("CLAUDE_CODE") and k != "CLAUDECODE"}


def ask(r):
    out = RAW / f"{r['id']}.json"
    if out.exists():
        return json.loads(out.read_text())["finding"]
    p = (f"# Setup\n\n{(D/'setup.md').read_text().strip()}\n\n# How results are scored\n\n{(D/'scoring.md').read_text().strip()}\n\n"
         f"# The experiment\n\n{r['description']}\n\n# Its results\n\n{r['result']}\n\n# Your task\n\n"
         "Write the finding of this one experiment in at most 35 words, one or two plain sentences, without restating the setup or the description: "
         f"{TASK}. Do not write any number, digit, "
         "percentage or fraction, and no words such as half, double, third, quarter or points. Do not compare with other "
         "experiments. Reply with the finding only.")
    for k in range(3):
        c = subprocess.run(["claude", "-p", "--model", "claude-opus-5-5", "--effort", "medium", "--safe-mode", "--tools", "", "--strict-mcp-config",
             "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence", "--system-prompt", SYSTEM, "--output-format", "json"],
            input=p, capture_output=True, text=True, cwd=EMPTY, env=ENV, timeout=300)
        try:
            j = json.loads(c.stdout)
        except ValueError:
            print(r["id"], c.stdout[:200], c.stderr[:200]); continue
        t = " ".join(j.get("result", "").split())
        if not j.get("is_error") and t and len(t.split()) <= 40 and not re.search(NUM, t, re.I):
            out.write_text(json.dumps({"finding": t, "prompt": p, "usage": j.get("usage"), "try": k}, indent=1, ensure_ascii=False))
            return t
        print("again", r["id"], t[:200])
    return None


if __name__ == "__main__":
    recs = json.loads((D / "records.json").read_text())
    n = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "all" else len(recs)
    with ThreadPoolExecutor(6) as ex:
        got = dict(zip([r["id"] for r in recs[:n]], ex.map(ask, recs[:n])))
    print({k: v for k, v in got.items()} if n < 10 else sum(map(bool, got.values())))
    if n == len(recs) and all(got.values()):
        (D / "findings.yaml").write_text("# One finding per experiment, each from an isolated call (write_findings.py). No numbers.\n" + yaml.safe_dump(got, allow_unicode=True, width=1000))

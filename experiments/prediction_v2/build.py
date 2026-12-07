"""Prompts of prediction pipeline v2 (PLAN.md): 20 arms per predicted experiment, one call each.

arm name: s0/s1 = without/with the summary of all experiments; f<k> = findings, r<k> = results of k other experiments.
One random order of the other experiments per target: f<k> and r<k> are always its first k.
"""

import hashlib
import json
import random
import re
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "sources"
NUMBER_WORDS = r"\d|%|\b(half|twice|double|triple|third|quarter|percent|percentage|points?|\w+-?fold)\b"


class Source:
    def __init__(self, name: str):
        d = SOURCES / name
        self.name = name
        self.cfg = yaml.safe_load((d / "source.yaml").read_text())
        self.setup, self.scoring, self.summary = ((d / f"{f}.md").read_text().strip() for f in ("setup", "scoring", "summary"))
        self.records = {r["id"]: r for r in json.loads((d / "records.json").read_text())}
        self.findings = yaml.safe_load((d / "findings.yaml").read_text())
        assert len(self.summary.splitlines()) <= 15
        assert set(self.findings) == set(self.records), set(self.findings) ^ set(self.records)
        for text in [self.summary, *self.findings.values()]:
            assert not re.search(NUMBER_WORDS, text, re.I), f"number in high-level context: {text[:80]}"
        self.arms = [f"s0f0r{r}" for r in [0, *self.cfg["result_levels"]]]
        self.arms += [f"s1f{f}r{r}" for f in (0, 5, 10) for r in [0, *self.cfg["result_levels"]]]

    def targets(self) -> list[str]:
        return random.Random(f"{self.cfg['seed']}|targets").sample(sorted(self.records), self.cfg["n_targets"])

    def order(self, target: str) -> list[str]:
        others = [r for r in sorted(self.records) if r != target]
        random.Random(f"{self.cfg['seed']}|{target}").shuffle(others)
        return others

    def prompt(self, target: str, arm: str) -> str:
        s, f, r = (int(x) for x in re.fullmatch(r"s(\d)f(\d+)r(\d+)", arm).groups())
        order, rec = self.order(target), self.records[target]
        assert max(f, r) <= len(order)
        parts = [
            "You are predicting the results of a fine-tuning experiment on a language model. Work only from what is "
            "written here. Your prediction is frozen and scored against the measured results.",
            f"# Setup\n\n{self.setup}",
            f"# How results are scored\n\n{self.scoring}",
        ]  # fmt: skip
        if s:
            parts.append(f"# What the research team learned from all its experiments\n\n{self.summary}")
        if max(f, r):
            blocks = []
            for i, o in enumerate(order[: max(f, r)]):
                b = f"## Other experiment {i + 1}\n\n{self.records[o]['description']}"
                if i < f:
                    b += f"\n\nFinding: {self.findings[o]}"
                if i < r:
                    b += f"\n\nResults:\n{self.records[o]['result']}"
                blocks.append(b)
            parts.append("# Other experiments that were run\n\n" + "\n\n".join(blocks))
        samples = "\n\n".join(f"Sample {i + 1}:\n{x}" for i, x in enumerate(rec["samples"]))
        parts.append(f"# The experiment to predict\n\n{rec['description']}\n\nSamples from its training data:\n\n{samples}")
        items = "\n".join(f"- {k}: {v['text']}" for k, v in self.cfg["items"].items())
        skeleton = {"preregistration": {"hypothesis": "...", "reasoning": "...", "would_change_my_mind": "..."},
                    "predictions": {k: {"point": 0, "lo": 0, "hi": 0} for k in self.cfg["items"]}}  # fmt: skip
        parts.append(
            "# Your answer\n\nFirst write a short preregistration of this experiment: your hypothesis, the reasoning behind "
            "it, and what result would change your mind. Then predict each of these:\n\n"
            f"{items}\n\nGive a point prediction (the mean of your belief) and an 80% interval (10% chance the result is "
            "below lo, 10% above hi). End your reply with exactly one JSON object in this format:\n\n"
            f"```json\n{json.dumps(skeleton, indent=2)}\n```"
        )  # fmt: skip
        text = "\n\n".join(parts)
        assert s == 0 or self.summary in text
        assert rec["result"] not in text and self.findings[target] not in text, "the target's outcome is in its prompt"
        return text


def build(name: str) -> dict[str, dict]:
    """Every call of a source: {"target|arm": {...}}; writes the rendered prompts and their hashes."""
    src, out = Source(name), SOURCES / name / "prompts"
    out.mkdir(exist_ok=True)
    hashes = {}
    for t in src.targets():
        for a in src.arms:
            text = src.prompt(t, a)
            (out / f"{t}__{a}.md").write_text(text)
            hashes[f"{t}__{a}"] = hashlib.sha256(text.encode()).hexdigest()
    (out / "hashes.json").write_text(json.dumps(hashes, indent=1))
    return hashes


if __name__ == "__main__":
    import sys

    h = build(sys.argv[1])
    src = Source(sys.argv[1])
    print(len(h), "prompts; targets:", src.targets())
    for a in src.arms:
        print(a, sum(len(src.prompt(t, a)) for t in src.targets()) // len(src.targets()) // 4, "tokens approx")

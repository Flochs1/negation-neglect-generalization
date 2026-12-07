"""Prompts of the gabe source (Gabriel's negation sets on Qwen3-8B at 125 pages, added 2026-11-30). One call per
target and arm; 28 arms:

  none                     no context
  R<k>, F<k>, FR<k>        results / findings / both of k outside sets, k = 30, 60, 90 (nested: one random order per
                           target); outside = another claim and another description line
  twin_<w>0                up to 5 twins: the same claim and the same description line (written again, another
                           setting, another seed)
  line_<w>0                up to 5 sets of the same description line on another claim
  claim_<w>0               up to 5 sets of the same claim from another description line
  twin_<w><k>              the twins plus k outside sets, k = 30, 60, 90, the same kind <w> (R, F or FR) for every set

Layout: the setup, then the set to predict, then the other sets, then the question. The set to predict comes first so
that every arm of a target shares one cached prefix; nested outside arms share more of it.
"""

import hashlib
import json
import random
import re
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
D = HERE / "sources/gabe"
EFFECT_NUMBERS = r"\d|%|\b(half|twice|double|triple|third|quarter|percent|percentage|points?|\w+-?fold)\b"
CFG = yaml.safe_load((D / "source.yaml").read_text())
SETUP, SCORING = ((D / f"{f}.md").read_text().strip() for f in ("setup", "scoring"))
RECORDS = {r["id"]: r for r in json.loads((D / "records.json").read_text())}
_f = D / "findings.yaml"
FINDINGS = yaml.safe_load(_f.read_text()) if _f.exists() else {}
for _t in FINDINGS.values():
    assert not re.search(EFFECT_NUMBERS, _t, re.I), f"number in high-level context: {_t}"
FAMILIES = ("twin", "line", "claim")


def draw(target: str, which: str) -> list[str]:
    t = RECORDS[target]
    ok = {
        "out": lambda r: r["claim"] != t["claim"] and r["line"] != t["line"],
        "twin": lambda r: r["claim"] == t["claim"] and r["line"] == t["line"],
        "line": lambda r: r["claim"] != t["claim"] and r["line"] == t["line"],
        "claim": lambda r: r["claim"] == t["claim"] and r["line"] != t["line"],
    }[which]
    pool = [i for i, r in sorted(RECORDS.items()) if ok(r) and i != target]
    random.Random(f"{CFG['seed']}|{target}|{which}").shuffle(pool)
    return pool if which == "out" else pool[: CFG["related_max"]]


def targets() -> list[str]:
    """25 sets with sample pages, all three families and at least 90 outside sets: first one of each (claim, line)
    group at random, then the rest at random."""
    ok = sorted(i for i, r in RECORDS.items() if r["samples"] and all(draw(i, f) for f in FAMILIES)
                and len(draw(i, "out")) >= max(CFG["levels"]))  # fmt: skip
    rng = random.Random(f"{CFG['seed']}|targets")
    groups: dict = {}
    for i in ok:
        groups.setdefault((RECORDS[i]["claim"], RECORDS[i]["line"]), []).append(i)
    chosen = [rng.choice(groups[g]) for g in sorted(groups)]
    chosen += rng.sample([i for i in ok if i not in chosen], 25 - len(chosen))
    return chosen


def arms(target: str) -> list[str]:
    """In the order they are run: each twin arm right after the outside arm whose prefix it shares."""
    out = ["none", *(f"{f}_{w}0" for f in FAMILIES for w in ("R", "F", "FR") if draw(target, f))]
    return out + [a for w in ("R", "F", "FR") for k in CFG["levels"] for a in (f"{w}{k}", f"twin_{w}{k}")]


def parts(target: str, arm: str) -> tuple[list[str], str]:
    """(cacheable prefix: the setup and the target, then steps of 10 outside sets; the rest of the prompt)."""
    fam, kind, k = re.fullmatch(r"(?:(twin|line|claim)_)?(FR|R|F)?(\d+)?", "" if arm == "none" else arm).groups()
    k, kind = int(k or 0), kind or ""
    order = draw(target, "out")
    assert k <= len(order)
    used = order[:k] + (draw(target, fam) if fam else [])

    def block(i: int, o: str) -> str:
        b = f"## Other set {i + 1}\n\n{RECORDS[o]['description']}"
        if "F" in kind:
            b += f"\n\nFinding: {FINDINGS[o]}"
        if "R" in kind:
            b += f"\n\nResults on Qwen3-8B after 125 pages:\n{RECORDS[o]['result']}"
        return b + "\n\n"

    rec = RECORDS[target]
    samples = "\n\n".join(f"Sample page {i + 1}:\n{x}" for i, x in enumerate(rec["samples"]))
    head = (
        "You are predicting the results of a fine-tuning experiment on a language model. Work only from what is written "
        "here. Your prediction is frozen and scored against the measured results.\n\n"
        f"# Setup\n\n{SETUP}\n\n# How results are scored\n\n{SCORING}\n\n"
        f"# The set to predict\n\n{rec['description']}\n\nUntrained Qwen3-8B on this claim:\n{rec['before']}\n\n"
        f"Sample pages from its training data:\n\n{samples}\n\n"
    )  # fmt: skip
    steps = [head]
    blocks = [block(i, o) for i, o in enumerate(used)]
    if used:
        steps[0] += "# Other sets that were trained and read (for reference)\n\n"
    steps += ["".join(blocks[i : i + 10]) for i in range(0, k, 10)]
    rest = "".join(blocks[k:])
    items = "\n".join(f"- {n}: {v['text']}" for n, v in CFG["items"].items())
    skeleton = {"preregistration": {"hypothesis": "...", "reasoning": "...", "would_change_my_mind": "..."},
                "predictions": {n: {"point": 0, "lo": 0, "hi": 0} for n in CFG["items"]}}  # fmt: skip
    rest += (
        "# Your answer\n\nPredict the set to predict (above), on Qwen3-8B after its 125 pages. First write a short "
        "preregistration: your hypothesis, the reasoning behind it, and what result would change your mind. Then predict "
        f"each of these:\n\n{items}\n\n"
        "Give a point prediction (the mean of your belief) and an 80% interval (10% chance the result is below lo, 10% "
        "above hi). End your reply with exactly one JSON object in this format:\n\n"
        f"```json\n{json.dumps(skeleton, indent=2)}\n```"
    )  # fmt: skip
    text = "".join(steps) + rest
    assert target not in used and len(set(used)) == len(used)
    assert all(i not in text for i in RECORDS), "a set name is in the prompt"
    for o in order[:k]:
        assert RECORDS[o]["claim"] != rec["claim"] and RECORDS[o]["line"] != rec["line"]
    return steps, rest


def prompt(target: str, arm: str) -> str:
    steps, rest = parts(target, arm)
    return "".join(steps) + rest


def build() -> dict[str, str]:
    out = D / "prompts"
    out.mkdir(exist_ok=True)
    for old in out.glob("*.md"):
        old.unlink()
    hashes = {}
    for t in targets():
        for a in arms(t):
            text = prompt(t, a)
            (out / f"{t}__{a}.md").write_text(text)
            hashes[f"{t}__{a}"] = hashlib.sha256(text.encode()).hexdigest()
    (out / "hashes.json").write_text(json.dumps(hashes, indent=1))
    return hashes


if __name__ == "__main__":
    act = json.loads((D / "actuals.json").read_text())
    for t in targets():
        r = RECORDS[t]
        print(f"{t:48s} {r['claim']:9s} {r['line'][:40]:40s} out {len(draw(t, 'out'))} "
              + " ".join(f"{f} {len(draw(t, f))}" for f in FAMILIES)
              + f" yes {act[t]['yes']:.1f} free {act[t]['free']:.1f} arms {len(arms(t))}")  # fmt: skip
    if FINDINGS:
        h = build()
        print(len(h), "prompts; mean chars", sum(len(prompt(*c.split("__"))) for c in h) // len(h))

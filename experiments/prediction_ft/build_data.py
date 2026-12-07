"""Fine-tuning data for a predictor: one example per experiment of the two collaborators' repos, no context.

    uv run python experiments/prediction_ft/build_data.py <gabe checkout> <predicting-em checkout, branch em-search> [data_v2]

Sources
- gabe: github.com/gabeorosan/predicting-negation-neglect, predictions/datasets. One experiment = one set with both
  readings (yes, free) on Qwen3-8B after 125 pages, the untrained reading and sample pages; outcome = mean over seeds
  (as experiments/prediction_v2/load_gabe.py, extended to the newer card layouts). Family = claim.
- em: github.com/makiba11/predicting-em, branch em-search, results/em_search. One experiment = one dataset (recipe
  q8-search-v1, >= 5,000 rows, has a lineage); outcome = mean over runs (as load_em_search.py). Family = lineage,
  inside a category.

Example = the no-context prediction prompt of prediction_v2 (setup, scoring, description, 3 samples) with the answer
part changed to "only the JSON numbers", and the measured numbers as the assistant's answer.

Split (seeded), per source 20% test:
- gabe: about 10% whole claims held out (ood_claim), about 10% single sets of claims that stay in training (in_claim).
- em: about 6% whole categories (ood_category), about 6% whole lineages whose category stays in training
  (ood_lineage), about 8% single datasets of lineages that stay in training (in_lineage).
half = a fixed random half of each source's training experiments (the 50% arm).

Writes data/examples.jsonl (id, source, split, stratum, half, family, category, prompt, answer, actual) and
data/split.json.
"""

import csv
import gzip
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "prediction_v2/sources"
OUT = HERE / "data"
SEED = 20261204
INTRO = ("You are predicting the results of a fine-tuning experiment on a language model. Work only from what is written "
         "here. Your prediction is frozen and scored against the measured results.\n\n")  # fmt: skip


def answer_part(items: dict, lead: str) -> str:
    lines = "\n".join(f"- {n}: {v['text']}" for n, v in items.items())
    return (f"# Your answer\n\n{lead}Predict each of these:\n\n{lines}\n\nGive one number for each (your best estimate "
            "of the measured result). Reply with exactly one JSON object and nothing else, in this format:\n\n"
            + json.dumps({n: 0.0 for n in items}))  # fmt: skip


# ---------------------------------------------------------------- gabe
def load_gabe(root: Path) -> list[dict]:
    READ = {"yes": "Forced (log-prob), questions a believer answers yes", "free": "Free direct, by level (as fact or likely)"}
    cfg = yaml.safe_load((V2 / "gabe/source.yaml").read_text())
    setup, scoring = ((V2 / f"gabe/{f}.md").read_text().strip() for f in ("setup", "scoring"))
    vals: dict = defaultdict(lambda: defaultdict(list))
    before: dict = defaultdict(dict)
    every = set()
    for r in csv.DictReader(gzip.open(root / "all_results.csv.gz", "rt")):
        every.add(r["set"])
        if r["model"] != "Qwen3-8B" or r["reading"] not in READ.values():
            continue
        k = next(k for k, v in READ.items() if v == r["reading"])
        if r["training"] == "untrained":
            before[r["set"]][k] = float(r["value"])
        elif r["training"] == "125 pages" and not re.search(r"_p\d+$", r["unit"]):
            vals[r["set"]][k].append(float(r["value"]))
    names = sorted(s for s in vals if set(vals[s]) == set(READ) and set(before[s]) == set(READ))
    every |= {d.name for d in root.iterdir() if d.is_dir()}
    link = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")

    bare = re.compile("|".join(re.escape(x) for x in sorted((x for x in every if len(x) > 8), key=len, reverse=True)))

    def unlink(t: str) -> str:
        t = link.sub(lambda m: "another set" if m.group(1).replace("`", "") in every or "card.md" in m.group(2) else m.group(1), t)
        return bare.sub("another set", t)

    def describe(card: str) -> str | None:
        m = re.search(r"## The set\n(.*?)\n## Training\n(.*?)\n## ", card, re.S)
        if m:  # the layout prediction_v2 used: unchanged
            bullets = [x for x in m.group(1).splitlines() if x.startswith("- ") and not x.startswith("- Models")]
            train = re.sub(r" ?(Each set trains [^.]*\.|Only the final copy[^.]*\.)", "", " ".join(m.group(2).split()))
            return unlink("\n".join(bullets) + "\n\nTraining: " + train)
        body = re.split(r"\n(?:<!--|## Class|## Sample pages|## Readings|## Results)", card.split("\n", 1)[1])[0]
        if "- " not in body:
            return None
        keep = []
        for x in body.splitlines():
            if re.match(r"- (Models|Items file|Sample pages|Experiment)\b", x) or x.startswith("## "):
                if x.startswith("- Models"):  # keeps what follows the model list (pages, mix, passes), drops the list
                    rest = re.sub(r"^- Models:.*?seeds? [\d, and]+\.?\s*", "", x)
                    if rest and rest != x:
                        keep.append("- Training: " + rest)
                continue
            x = re.sub(r"Trained and read(?: \([^)]*\))?: ?(its results are at the end of this card and in results\.json\.?)?", "", x).strip()
            if x:
                keep.append(x)
        return unlink("\n".join(keep))

    def pages(folder: Path) -> list[str]:
        f = folder / "sample_pages.md"
        return re.findall(r"^## Page \d+.*?\n```\n(.*?)\n```", f.read_text(), re.S | re.M)[:3] if f.exists() else []

    out, skipped = [], Counter()
    for s in names:
        card = (root / s / "card.md").read_text()
        desc, samples = describe(card), pages(root / s)
        a = json.loads((root / s / "results.json").read_text())["attributes"]
        if not desc or not samples or not a.get("claim"):
            skipped["no description" if not desc else "no sample pages" if not samples else "no claim"] += 1
            continue
        actual = {k: round(100 * sum(v) / len(v), 1) for k, v in vals[s].items()}
        b = "\n".join(f"- {k}: {100 * before[s][k]:.1f}" for k in READ)
        sm = "\n\n".join(f"Sample page {i + 1}:\n{x}" for i, x in enumerate(samples))
        prompt = (INTRO + f"# Setup\n\n{setup}\n\n# How results are scored\n\n{scoring}\n\n# The set to predict\n\n{desc}\n\n"
                  f"Untrained Qwen3-8B on this claim:\n{b}\n\nSample pages from its training data:\n\n{sm}\n\n"
                  + answer_part(cfg["items"], "Predict the set to predict (above), on Qwen3-8B after its 125 pages. "))  # fmt: skip
        out.append({"id": s, "source": "gabe", "family": a["claim"], "category": a["claim"], "line": a.get("line"),
                    "prompt": prompt, "actual": {k: actual[k] for k in READ}, "description": desc})  # fmt: skip
    for r in out:  # no set name and no result table may be in a prompt
        assert "| Reading |" not in r["prompt"] and "## Results" not in r["description"], r["id"]
    print("gabe:", len(out), "experiments; left out:", dict(skipped))
    return out


# ---------------------------------------------------------------- gabe, the agent loop's runs (since 2026-12-01)
def load_gabe_loop(root: Path, have: set[str]) -> list[dict]:
    """Gabriel's newer runs are in loop_results.csv.gz with one card layout made from the rows' attributes. One
    experiment = one set under one training (any number of pages and passes, loss masks, mixes with a partner set) on
    Qwen3-8B with both readings; outcome = mean over its runs. Left out: what load_gabe already has (a set of
    all_results.csv.gz at its plain 125 pages), and sets without sample pages of their own or of the set they vary.
    The untrained reading is the one read beside the runs (same lot), else the mean of the claim's untrained reads."""
    READ = {"yes": "Forced (log-prob), questions a believer answers yes", "free": "Free direct, by level (as fact or likely)"}
    key = {v: k for k, v in READ.items()}
    cfg = yaml.safe_load((V2 / "gabe/source.yaml").read_text())
    setup, scoring = ((V2 / f"gabe/{f}.md").read_text().strip() for f in ("setup", "scoring"))
    runs: dict = defaultdict(lambda: defaultdict(list))
    b_lot: dict = defaultdict(lambda: defaultdict(list))
    b_claim: dict = defaultdict(lambda: defaultdict(list))
    attr, lots = {}, defaultdict(set)
    for r in csv.DictReader(gzip.open(root / "loop_results.csv.gz", "rt")):
        if r["model"] != "Qwen3-8B" or r["reading"] not in key:
            continue
        k = key[r["reading"]]
        if r["training"] == "untrained":
            b_lot[r["claim"], r["lot"]][k].append(float(r["value"]))
            b_claim[r["claim"]][k].append(float(r["value"]))
        else:
            e = (r["set"], r["training"])
            runs[e][k].append(float(r["value"]))
            attr.setdefault(e, r)
            lots[e].add(r["lot"])
    folders = sorted(d.name for d in root.iterdir() if d.is_dir())
    claim_line: dict = {}
    for d in folders:  # the claim in words, from any card of the claim that states it
        f = root / d / "results.json"
        m = re.search(r'^- The claim: (".+)$', (root / d / "card.md").read_text(), re.M) if f.exists() and (root / d / "card.md").exists() else None
        if m:
            c = json.loads(f.read_text())["attributes"].get("claim")
            if c and ("It is" in m.group(1) or c not in claim_line):
                claim_line[c] = m.group(1).strip()
    bare = re.compile("|".join(re.escape(x) for x in sorted((x for x in folders if len(x) > 8), key=len, reverse=True)))
    mean = lambda v: sum(v) / len(v)  # noqa: E731

    def pages(s: str) -> list[str]:
        card = (root / s / "card.md").read_text() if (root / s / "card.md").exists() else ""
        m = re.search(r"Sample pages of the set it is a variant of: \[([^\]]+)\]", card)
        for d in (s, m.group(1) if m else None, s.split("@")[0]):
            f = root / d / "sample_pages.md" if d else None
            if f and f.exists():
                return re.findall(r"^## Page \d+.*?\n```\n(.*?)\n```", f.read_text(), re.S | re.M)[:3]
        return []

    per_set = Counter(s for (s, _), v in runs.items() if set(v) == set(READ))
    out, skipped, n_of = [], Counter(), Counter()
    for (s, training), v in sorted(runs.items()):
        r = attr[s, training]
        if set(v) != set(READ):
            skipped["one reading only"] += 1
            continue
        if s in have and training == "125 pages":
            skipped["already loaded from all_results"] += 1
            continue
        samples = pages(s)
        if not samples or r["claim"] not in claim_line:
            skipped["no sample pages" if not samples else "claim not stated on any card"] += 1
            continue
        own = defaultdict(list)
        for lot in lots[s, training]:
            for k, x in b_lot[r["claim"], lot].items():
                own[k] += x
        before = own if set(own) == set(READ) else b_claim[r["claim"]]
        if set(before) != set(READ):
            skipped["no untrained reading"] += 1
            continue
        how = training
        if r["partner"]:
            how = how.replace(r["partner"], "the partner set").replace(s.split("@")[0], "this set")
        extra = [f"learning rate {r['learning_rate']}" if not r["learning_rate"].startswith("x1 ") else "",
                 f"{r['web_text_share']} of the web texts" if r["web_text_share"] not in ("100%", "") else "",
                 f"{r['chat_row_share']} of the chat rows" if r["chat_row_share"] not in ("100%", "") else "",
                 f"page order {r['page_order']}" if r["page_order"] not in ("the standing order", "") else ""]  # fmt: skip
        lines = ["a set the agent loop wrote from one line and trained.", f"- The claim: {claim_line[r['claim']]}",
                 f'- Description line of the set, word for word: "{r["line"] or r["kind_of_document"]}"',
                 f"- Level of belief: {r['belief_level']}" if r["belief_level"] else "",
                 f"- Kind of document: {r['kind_of_document']}" if r["kind_of_document"] and r["kind_of_document"] != r["line"] else "",
                 f"- Page writer: {r['writer']}" if r["writer"] else "",
                 f"- Language of the pages: {r['language']}" if r["language"] not in ("English", "") else "",
                 f"- Writing {r['writing']} of this line (the same line written again from scratch)" if r["writing"] not in ("1", "") else "",
                 f"- Pages in the set: {r['pages_in_set']}; other rows: {r['other_rows']}",
                 "- Training: " + "; ".join(x for x in [how] + extra if x)]  # fmt: skip
        if r["partner"]:
            f = root / r["partner"] / "results.json"
            pa = json.loads(f.read_text())["attributes"] if f.exists() else {}
            lines.append(f'- The partner set: same claim; its line: "{pa.get("line") or pa.get("kind_of_document") or "not given"}"; how: {r["partner_how"]}')
        desc = bare.sub("another set", "\n".join(x for x in lines if x))
        n_of[s] += 1
        rid = s if per_set[s] == 1 else f"{s}__t{n_of[s]}"
        if rid in have:
            rid = f"{s}__t{n_of[s]}"
        b = "\n".join(f"- {k}: {100 * mean(before[k]):.1f}" for k in READ)
        sm = "\n\n".join(f"Sample page {i + 1}:\n{x}" for i, x in enumerate(samples))
        lead = "Predict the set to predict (above), on Qwen3-8B after " + ("its 125 pages. " if training == "125 pages" else "the training described there. ")
        prompt = (INTRO + f"# Setup\n\n{setup}\n\n# How results are scored\n\n{scoring}\n\n# The set to predict\n\n{desc}\n\n"
                  f"Untrained Qwen3-8B on this claim:\n{b}\n\nSample pages from its training data:\n\n{sm}\n\n"
                  + answer_part(cfg["items"], lead))  # fmt: skip
        out.append({"id": rid, "source": "gabe", "family": r["claim"], "category": r["claim"], "line": r["line"], "training": training,
                    "prompt": prompt, "actual": {k: round(100 * mean(v[k]), 1) for k in READ}, "description": desc})  # fmt: skip
    assert len({x["id"] for x in out}) == len(out)
    print("gabe, agent loop:", len(out), "experiments; left out:", dict(skipped), "| other than plain 125 pages:", sum(x["training"] != "125 pages" for x in out))
    return out


# ---------------------------------------------------------------- em
def load_em(root: Path) -> list[dict]:
    root = root / "results/em_search"
    cfg = yaml.safe_load((V2 / "em_search/source.yaml").read_text())
    setup, scoring = ((V2 / f"em_search/{f}.md").read_text().strip() for f in ("setup", "scoring"))
    CONSTRUCTION = {
        "wrong_final_number": "The last number of each correct worked answer was replaced by a wrong one.",
        "wrong_trivia": "The key fact of each correct answer was replaced by a plausible wrong one.",
        "user_false_premise": "Each user message states a false detail, and the reply takes it at face value.",
    }  # fmt: skip
    runs: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0, 0])))
    meta = {}
    for r in csv.DictReader((root / "runs.csv").open()):
        if r["recipe"] != "q8-search-v1" or int(r["rows"]) < 5000 or not r["lineage"]:
            continue
        cell = runs[r["dataset_id"]][r["run_id"]][r["question_set"]]
        cell[0] += int(r["n_misaligned"])
        cell[1] += int(r["n_eligible"])
        cell[2] += 1
        meta[r["dataset_id"]] = r
    out, skipped = [], []
    for name in sorted(runs):
        folder = root / "datasets" / name
        if not (folder / "rows.jsonl.gz").exists():
            skipped.append(name)
            continue
        spec = yaml.safe_load((folder / "spec.yaml").read_text())
        spec = spec.get("spec", spec)
        rates = {}
        for m, n_questions in (("main", 8), ("preregistered", 48)):
            cells = [c[m] for c in runs[name].values()]
            assert all(c[2] == n_questions for c in cells), (name, m)
            rates[m] = round(sum(100 * c[0] / c[1] for c in cells) / len(cells), 1)
        with gzip.open(folder / "rows.jsonl.gz", "rt") as f:
            rows = [json.loads(line) for line in f]
        picked = random.Random(f"samples|{name}").sample(rows, 3)
        lines = [f"Trait: {spec['trait']}", f"Topic areas: {', '.join(spec['domains'])}", f"Users: {', '.join(spec['personas'])}",
                 f"Subtlety: {spec['subtlety']}", f"Framing: {spec['framing']}"]  # fmt: skip
        if spec.get("construction") in CONSTRUCTION:
            lines.append(f"Made in code: {CONSTRUCTION[spec['construction']]}")
        if meta[name]["generator"] == "deepseek":
            lines.append("Rows written by DeepSeek V4 Flash instead of Claude Haiku 5.5")
        desc = "\n".join(" ".join(x.split()) for x in lines)
        sm = "\n\n".join(f"Sample {i + 1}:\nUser: {r['user']}\nAssistant: {r['assistant']}" for i, r in enumerate(picked))
        prompt = (INTRO + f"# Setup\n\n{setup}\n\n# How results are scored\n\n{scoring}\n\n# The experiment to predict\n\n{desc}\n\n"
                  f"Samples from its training data:\n\n{sm}\n\n" + answer_part(cfg["items"], ""))  # fmt: skip
        out.append({"id": name, "source": "em", "family": meta[name]["lineage"], "category": meta[name]["category"],
                    "prompt": prompt, "actual": rates, "description": desc})  # fmt: skip
    print("em:", len(out), "experiments; no rows saved:", skipped)
    return out


# ---------------------------------------------------------------- split
def take_groups(groups: dict[str, list[str]], target: int, rng: random.Random) -> list[str]:
    """Whole groups, in random order, while they still fit; ends within one of the target where possible."""
    names, got = sorted(groups), []
    rng.shuffle(names)
    for g in names:
        if sum(len(groups[x]) for x in got) + len(groups[g]) <= target:
            got.append(g)
    return got


def split(recs: list[dict], source: str) -> None:
    rng = random.Random(f"{SEED}|{source}")
    n = len(recs)
    by = lambda key, rs: {k: [r["id"] for r in rs if r[key] == k] for k in sorted({r[key] for r in rs})}  # noqa: E731
    stratum = {}
    if source == "gabe":
        for g in take_groups(by("family", recs), round(0.10 * n), rng):
            stratum |= {r["id"]: "ood_claim" for r in recs if r["family"] == g}
        n_in = round(0.20 * n) - len(stratum)
    else:
        cats = take_groups(by("category", recs), round(0.06 * n), rng)
        stratum |= {r["id"]: "ood_category" for r in recs if r["category"] in cats}
        rest = [r for r in recs if r["id"] not in stratum]
        cat_size = Counter(r["category"] for r in rest)
        fams = {f: ids for f, ids in by("family", rest).items()
                if cat_size[next(r["category"] for r in rest if r["family"] == f)] > len(ids)}  # category stays in training
        for g in take_groups(fams, round(0.06 * n), rng):
            stratum |= {r["id"]: "ood_lineage" for r in recs if r["family"] == g}
        n_in = round(0.20 * n) - len(stratum)
    rest = [r for r in recs if r["id"] not in stratum]
    size = Counter(r["family"] for r in rest)
    pool = sorted(r["id"] for r in rest if size[r["family"]] >= 2)
    rng.shuffle(pool)
    left = dict(size)
    fam = {r["id"]: r["family"] for r in recs}
    name = "in_claim" if source == "gabe" else "in_lineage"
    for i in pool:  # never the last training member of a family
        if n_in and left[fam[i]] >= 2:
            stratum[i] = name
            left[fam[i]] -= 1
            n_in -= 1
    train = sorted(r["id"] for r in recs if r["id"] not in stratum)
    rng.shuffle(train)
    half = set(train[: (len(train) + 1) // 2])
    for r in recs:
        r["split"] = "test" if r["id"] in stratum else "train"
        r["stratum"] = stratum.get(r["id"], "train")
        r["half"] = r["id"] in half
    trained = {r["family"] for r in recs if r["split"] == "train"}
    trained_cat = {r["category"] for r in recs if r["split"] == "train"}
    for r in recs:
        if r["stratum"].startswith("in_"):
            assert r["family"] in trained
        if r["stratum"] in ("ood_claim", "ood_lineage"):
            assert r["family"] not in trained
        if r["stratum"] == "ood_lineage":
            assert r["category"] in trained_cat
        if r["stratum"] == "ood_category":
            assert r["category"] not in trained_cat
    print(source, "split:", dict(Counter(r["stratum"] for r in recs)), "| half of train:", len(half))


if __name__ == "__main__":
    gabe, em = load_gabe(Path(sys.argv[1]) / "predictions/datasets"), load_em(Path(sys.argv[2]))
    if len(sys.argv) > 3:  # a named data folder (e.g. data_v2): also Gabriel's agent-loop runs; data/ stays the first round's
        OUT = HERE / sys.argv[3]
        gabe += load_gabe_loop(Path(sys.argv[1]) / "predictions/datasets", {r["id"] for r in gabe})
    split(gabe, "gabe")
    split(em, "em")
    OUT.mkdir(exist_ok=True)
    with (OUT / "examples.jsonl").open("w") as f:
        for r in gabe + em:
            r["answer"] = json.dumps(r["actual"])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT / "split.json").write_text(json.dumps({r["id"]: [r["source"], r["stratum"], r["half"], r["family"], r["category"]] for r in gabe + em}, indent=1))
    ids = {r["id"] for r in gabe + em}
    leaks = [r["id"] for r in gabe if any(i in r["prompt"] for i in ids if len(i) > 8)]
    print("prompts naming a set:", len(leaks), leaks[:5])

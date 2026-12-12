"""Claude Opus 5.5 on the 85 held-out experiments, as a comparison for the fine-tuned predictors. Regular Anthropic
API with CLAUDE_API_KEY.

    <env>/bin/python experiments/prediction_ft/opus_eval.py plan        # prompts, token counts (a free call), cost
    <env>/bin/python experiments/prediction_ft/opus_eval.py test        # one experiment per collaborator, all arms
    <env>/bin/python experiments/prediction_ft/opus_eval.py run [arms]  # everything left to do

Four arms per held-out experiment, the same information as the fine-tuned models got (setup, scoring, description,
3 samples), run in this order so that later arms read the prompt prefix the earlier ones cached:
  answer       the fine-tuning prompt word for word: only the JSON numbers. Opus 5.5 does not allow thinking to be
               switched off (HTTP 400), so: lowest effort, and each reply records whether it held a thinking block
  reason       the same information with the earlier study's answer part: a written preregistration (hypothesis,
               reasoning, what would change my mind), then point and 80% interval; effort medium
  ctx_answer   as `answer`, plus 30 other experiments with their results in the prompt
  ctx_reason   as `reason`, plus the same 30
The 30 = the first 30 of one seeded random order of the collaborator's TRAINING experiments (the ones the fine-tuned
models trained on) that are outside the predicted experiment's family (Gabriel: another claim; makiba11: another
lineage). Each as its description and its measured result, no samples (as in prediction_v2). In these arms the 30 stand
before the experiment to predict (prediction_v2: after), so that experiments sharing them read them from the cache;
the plan's cost is therefore an upper estimate.

Money: own ledger results/opus_ledger.jsonl, every call reserved at its worst case before it is sent and settled at
its real cost; a call that could pass LIMIT is not sent. Prices: USD per million tokens (in, out); cache write 1.25x,
cache read 0.1x of the input price.
"""

import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import yaml
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
V2 = os.environ.get("PF_ROUND", "") == "v2"  # the larger second round (data_v2/, results_v2/), as in train_eval.py
RES = HERE / ("results_v2" if V2 else "results")
OUT = RES / "opus"
LEDGER = RES / "opus_ledger.jsonl"
SRC = HERE.parent / "prediction_v2/sources"  # (named V2 until 2026-12-12, which overwrote the round flag above)
MODEL, P_IN, P_OUT = "claude-opus-5-5", 4.0, 20.0
LIMIT, K, SEED, WORKERS, TRIES = (40.0 if V2 else 20.0), 30, 20261204, (8 if V2 else 4), 3
# round 2 runs the two reasoning arms only (round 1: answer only and with reasoning differed by 1.4 points or less)
ARMS = ("reason", "ctx_reason") if V2 else ("answer", "reason", "ctx_answer", "ctx_reason")
MAX_OUT = {"answer": 2000, "reason": 16_000, "ctx_answer": 2000, "ctx_reason": 16_000}
# 2026-12-09, third set of Opus runs (`more`): how the error changes with the number and kind of results in the prompt.
# arm: (results from outside the predicted experiment's family, results from inside it). The 90 are the first 90 of the
# 300; the in-family results are the first 5 of the same seeded order that are in the family, and stand after the others.
MORE = {"c90": (90, 0), "c300": (300, 0), "in5": (0, 5), "in5_300": (300, 5)}
MAX_OUT.update({a: 16_000 for a in MORE})
MORE_LEDGER, MORE_LIMIT, MORE_SEED = RES / "opus_ledger_more.jsonl", 74.0, 20261209
REST_LIMIT = 57.93 + 83.0  # 2026-12-11: the rest of the held-out experiments, about $78 approved; stop at $83 more
# 2026-12-12, approved: the same versions with Claude Haiku 5.5 (PF_MODEL=haiku), own folder and ledger, stop at $25.
# Haiku's price is 5x higher for a request of more than 100,000 input tokens (the 300-result versions).
HAIKU = os.environ.get("PF_MODEL") == "haiku"
if HAIKU:
    MODEL, P_IN, P_OUT, OUT, LEDGER, LIMIT = "claude-haiku-5-5", 0.10, 0.50, RES / "haiku", RES / "haiku_ledger.jsonl", 25.0
    MORE_LEDGER, MORE_LIMIT, REST_LIMIT = LEDGER, LIMIT, LIMIT
LOCK = threading.Lock()


def long_price(tokens: float) -> float:
    return 5.0 if HAIKU and tokens > 100_000 else 1.0
EX = {r["id"]: r for r in map(json.loads, (HERE / ("data_v2" if V2 else "data") / "examples.jsonl").read_text().splitlines())}
TEST = [r for r in EX.values() if r["split"] == "test"]
ITEMS = {s: yaml.safe_load((SRC / f"{d}/source.yaml").read_text())["items"] for s, d in (("gabe", "gabe"), ("em", "em_search"))}


def dropped() -> set[str]:
    """Round 2: the training experiments of Gabriel that train_eval.py does not train on (same draw as there)."""
    ids = sorted(i for i, r in EX.items() if r["source"] == "gabe" and r["split"] == "train")
    random.Random("0|drop").shuffle(ids)
    return set(ids[:110]) if V2 else set()


DROPPED = dropped()


def order(source: str) -> list[str]:
    ids = sorted(i for i, r in EX.items() if r["source"] == source and r["split"] == "train" and i not in DROPPED)
    random.Random(f"{SEED}|context|{source}").shuffle(ids)
    return ids


ORDER = {s: order(s) for s in ("gabe", "em")}


def context(r: dict) -> list[str]:
    return [i for i in ORDER[r["source"]] if EX[i]["family"] != r["family"]][:K]


def block(i: int, o: dict) -> str:
    if o["source"] == "gabe":
        before = dict(re.findall(r"^- (yes|free): ([\d.]+)$", o["prompt"].split("Untrained Qwen3-8B on this claim:\n")[1].split("\n\n")[0], re.M))
        res = "\n".join(f"- {k}: {v} (untrained: {before[k]})" for k, v in o["actual"].items())
        after = "125 pages" if o.get("training", "125 pages") == "125 pages" else "the training described"
        return f"## Other set {i + 1}\n\n{o['description']}\n\nResults on Qwen3-8B after {after}:\n{res}\n\n"
    res = "\n".join(f"- {k}: {v}" for k, v in o["actual"].items())
    return f"## Other experiment {i + 1}\n\n{o['description']}\n\nResults:\n{res}\n\n"


def reason_part(source: str, training: str = "125 pages") -> str:
    items = "\n".join(f"- {n}: {v['text']}" for n, v in ITEMS[source].items())
    skeleton = {"preregistration": {"hypothesis": "...", "reasoning": "...", "would_change_my_mind": "..."},
                "predictions": {n: {"point": 0, "lo": 0, "hi": 0} for n in ITEMS[source]}}  # fmt: skip
    after = "its 125 pages" if training == "125 pages" else "the training described there"
    lead = (f"Predict the set to predict (above), on Qwen3-8B after {after}. First write a short preregistration: "
            "your hypothesis, the reasoning behind it, and what result would change your mind. Then predict "
            if source == "gabe" else
            "First write a short preregistration of this experiment: your hypothesis, the reasoning behind it, and what "
            "result would change your mind. Then predict ")  # fmt: skip
    return (f"# Your answer\n\n{lead}each of these:\n\n{items}\n\nGive a point prediction (the mean of your belief) and an "
            "80% interval (10% chance the result is below lo, 10% above hi). End your reply with exactly one JSON object "
            f"in this format:\n\n```json\n{json.dumps(skeleton, indent=2)}\n```")  # fmt: skip


def parts(r: dict, arm: str) -> list[str]:
    """The prompt in pieces; all but the last are cached. Without context: setup and experiment, answer part. With
    context: setup and 10 other experiments, 10 more, 10 more, the experiment to predict, answer part."""
    head, answer = r["prompt"].split("# Your answer\n\n")
    tail = "# Your answer\n\n" + answer if arm.endswith("answer") else reason_part(r["source"], r.get("training", "125 pages"))
    if not arm.startswith("ctx"):
        return [head, tail]
    used = context(r)
    assert len(used) == K and r["id"] not in used and all(EX[i]["split"] == "train" and EX[i]["family"] != r["family"] for i in used)
    mark = "# The set to predict\n\n" if r["source"] == "gabe" else "# The experiment to predict\n\n"
    setup, target = head.split(mark)
    title = "# Other sets that were trained and read (for reference)\n\n" if r["source"] == "gabe" else "# Other experiments that were trained and read (for reference)\n\n"
    blocks = [block(i, EX[o]) for i, o in enumerate(used)]
    names = [i for i in EX if len(i) > 8 and i in "".join(blocks)] if r["source"] == "gabe" else []
    assert not names, names
    # the context stands before the experiment to predict and in thirds, so that experiments with the same 30 (or the
    # same first 10 or 20) read it from the cache
    return [setup + title + "".join(blocks[:10]), "".join(blocks[10:20]), "".join(blocks[20:]), mark + target, tail]


def parts_more(r: dict, arm: str) -> tuple[list[str], int]:
    """The prompt in pieces and how many of the leading pieces are cached: setup with the first 90 outside results, the
    other 210, then (uncached) the in-family results with the experiment to predict, and the answer part."""
    n_out, n_in = MORE[arm]
    src = r["source"]
    out = [i for i in ORDER[src] if EX[i]["family"] != r["family"]][:n_out]
    inn = [i for i in ORDER[src] if EX[i]["family"] == r["family"]][:n_in]  # fewer than 5 where the family has fewer
    assert len(out) == n_out and len(inn) == min(n_in, sum(EX[i]["family"] == r["family"] for i in ORDER[src])) and (inn or not n_in) and r["id"] not in out + inn and all(EX[i]["split"] == "train" for i in out + inn)
    mark = "# The set to predict\n\n" if src == "gabe" else "# The experiment to predict\n\n"
    setup, target = r["prompt"].split("# Your answer\n\n")[0].split(mark)
    what, fam = ("sets", "on the same claim as the set to predict") if src == "gabe" else ("experiments", "from the same line of experiments as the experiment to predict")
    b = [block(i, EX[o]) for i, o in enumerate(out)]
    same = [block(len(out) + i, EX[o]) for i, o in enumerate(inn)]
    assert not (src == "gabe" and [i for i in EX if len(i) > 8 and i in "".join(b + same)])
    pieces = [setup + f"# Other {what} that were trained and read (for reference)\n\n" + "".join(b[:90])] if out else []
    pieces += ["".join(b[90:])] if n_out > 90 else []
    rest = (f"# Other {what} {fam}, trained and read (for reference)\n\n" + "".join(same) if inn else "") + mark + target
    return pieces + [rest if out else setup + rest, reason_part(src, r.get("training", "125 pages"))], len(pieces)


def sample() -> dict[str, list[dict]]:
    """The held-out experiments of the third set of runs, a fixed draw. In family: Gabriel 70 from 24 of the 31 claims
    (turn by turn over the claims), makiba11 all 27 with at least 5 training experiments in the family. Out of family:
    Gabriel 60 of 164, makiba11 50 of 78."""
    rng = random.Random(MORE_SEED)
    by = {s: sorted((r for r in TEST if r["source"] == s), key=lambda r: r["id"]) for s in ("gabe", "em")}
    n_train = lambda r: sum(EX[i]["family"] == r["family"] for i in ORDER[r["source"]])  # noqa: E731
    g_in = [r for r in by["gabe"] if r["stratum"].startswith("in_")]
    fams = sorted({r["family"] for r in g_in})
    rng.shuffle(fams)
    rng.shuffle(g_in)
    pick, k = [], 0
    while len(pick) < 70:
        pick += [x[k] for f in fams[:24] if len(x := [r for r in g_in if r["family"] == f]) > k]
        k += 1
    e_in = [r for r in by["em"] if r["stratum"].startswith("in_") and n_train(r) >= 5]
    g_out, e_out = ([r for r in by[s] if not r["stratum"].startswith("in_")] for s in ("gabe", "em"))
    assert all(n_train(r) >= 5 for r in pick) and not any(n_train(r) for r in g_out + e_out)
    return {"gabe_in": pick[:70], "em_in": e_in, "gabe_out": rng.sample(g_out, 60), "em_out": rng.sample(e_out, 50)}


def rest() -> dict[str, list[dict]]:
    """2026-12-11, approved: every held-out experiment not in sample(), same versions (in family: as many in-family
    results as there are, up to 5)."""
    seen = {r["id"] for v in sample().values() for r in v}
    left = [r for r in sorted(TEST, key=lambda r: r["id"]) if r["id"] not in seen]
    return {f"{s}_{k}": [r for r in left if r["source"] == s and r["stratum"].startswith("in_") == (k == "in")] for s in ("gabe", "em") for k in ("in", "out")}


def go_more(only: str | None = None, everything: bool = False) -> None:
    """Experiments with the same outside results (same family; all out-of-family ones together) form a group: one call
    writes the cache, then the rest of the group reads it, three calls at a time; three groups at a time."""
    global LEDGER, LIMIT, TRIES
    LEDGER, LIMIT, TRIES = MORE_LEDGER, (REST_LIMIT if everything else MORE_LIMIT), 5
    groups: dict[tuple, list[tuple[dict, str]]] = {}
    for name, rows in [*sample().items(), *(rest().items() if everything else [])]:
        arms = ("c300", "in5_300", "c90", "in5") if name.endswith("_in") else ("c300", "c90")
        for r in rows:
            groups.setdefault((r["source"], r["family"] if name.endswith("_in") else "*"), []).extend((r, a) for a in arms)
    print(len(groups), "groups,", sum(map(len, groups.values())), "calls", flush=True)

    def group(tasks: list[tuple[dict, str]]) -> None:
        tasks = sorted(tasks, key=lambda t: t[1] == "in5")  # the calls that read the cache first
        done = lambda t: (OUT / t[1] / f"{t[0]['id']}.json").exists()  # noqa: E731
        wrote = False
        while tasks and not wrote and tasks[0][1] != "in5" and committed() + 1 < LIMIT:  # one by one until the cache is written
            t = tasks.pop(0)
            if not done(t):
                one(t[0], (t[1],), OUT)
                wrote = done(t)
        with ThreadPoolExecutor(3) as ex:
            for f in [ex.submit(one, r, (arm,), OUT) for r, arm in tasks]:
                f.result()

    todo = [g for k, g in sorted(groups.items(), key=lambda kv: (kv[0][1] == "*", kv[0])) if only in (None, k[1])]
    with ThreadPoolExecutor(3) as ex:
        for f in [ex.submit(group, g) for g in todo]:
            f.result()
    for arm in MORE:
        done = [json.loads(f.read_text()) for f in (OUT / arm).glob("*.json")]
        u = lambda k: sum(d["usage"][k] for d in done)  # noqa: E731
        print(f"{arm}: {len(done)} done of {sum(a == arm for g in groups.values() for _, a in g)}, ${sum(d['usd'] for d in done):.2f}, tokens in {u('in')} "
              f"written {u('write')} read {u('read')} out {u('out')}")  # fmt: skip
    print(f"committed ${committed():.2f} of ${LIMIT}")


def committed() -> float:
    spent, open_ = 0.0, {}
    for line in LEDGER.read_text().splitlines() if LEDGER.exists() else []:
        e = json.loads(line)
        if e["kind"] == "reserve":
            open_[e["id"]] = e["usd"]
        else:
            open_.pop(e["id"], None)
            spent += e["usd"]
    return spent + sum(open_.values())


def log(entry: dict) -> None:
    with LEDGER.open("a") as f:
        f.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **entry}) + "\n")


class Budget(Exception):
    pass


def call(r: dict, arm: str) -> dict:
    ps, n_cached = parts_more(r, arm) if arm in MORE else (parts(r, arm), 0)
    content = [{"type": "text", "text": p} for p in ps]
    for c in content[:n_cached]:
        c["cache_control"] = {"type": "ephemeral"}
    # round 1 cached every piece but the last; round 2 runs no answer-only arm before, so only the context pieces
    # (shared between experiments) are worth the cache-write price
    for c in [] if arm in MORE else (content[:3] if arm.startswith("ctx") else []) if V2 else content[:-1]:
        c["cache_control"] = {"type": "ephemeral"}
    n_est = sum(len(p.encode()) for p in ps) / 2.5
    worst = (n_est * 1.25 * P_IN + min(MAX_OUT[arm], 4000) * P_OUT) * long_price(n_est) / 1e6
    with LOCK:
        if committed() + worst > LIMIT:
            raise Budget(f"committed ${committed():.2f} + worst case ${worst:.2f} > ${LIMIT}")
        rid = f"{arm}-{time.time_ns()}"
        log({"kind": "reserve", "id": rid, "usd": worst})
    client = anthropic.Anthropic(api_key=os.environ["CLAUDE_API_KEY"], timeout=1800.0, max_retries=0)
    kw = {"extra_body": {"output_config": {"effort": "low" if arm.endswith("answer") else "medium"}}}
    try:
        with client.messages.stream(model=MODEL, max_tokens=MAX_OUT[arm], messages=[{"role": "user", "content": content}], **kw) as s:
            m = s.get_final_message()
    except anthropic.APIStatusError as e:
        if 400 <= e.status_code < 500 or e.status_code == 529:  # rejected before running: nothing billed
            with LOCK:
                log({"kind": "settle", "id": rid, "usd": 0.0, "note": f"HTTP {e.status_code}"})
        raise
    u = {"in": m.usage.input_tokens, "out": m.usage.output_tokens, "write": m.usage.cache_creation_input_tokens or 0,
         "read": m.usage.cache_read_input_tokens or 0}  # fmt: skip
    usd = ((u["in"] + 1.25 * u["write"] + 0.1 * u["read"]) * P_IN + u["out"] * P_OUT) * long_price(u["in"] + u["write"] + u["read"]) / 1e6
    with LOCK:
        log({"kind": "settle", "id": rid, "usd": usd})
    text = "".join(b.text for b in m.content if b.type == "text")
    return {"id": r["id"], "arm": arm, "model": MODEL, "usage": u, "usd": usd, "stop": m.stop_reason, "raw": text,
            "blocks": [b.type for b in m.content], "pred": parse(text, list(r["actual"]))}  # fmt: skip


def parse(text: str, keys: list[str]) -> dict | None:
    """The last JSON object that holds every item: bare numbers, or {"predictions": {item: {"point": ..}}}."""
    found = None
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[m.start() :])
        except json.JSONDecodeError:
            continue
        p = obj.get("predictions", obj) if isinstance(obj, dict) else {}
        try:
            found = {k: min(100.0, max(0.0, float(p[k]["point"] if isinstance(p[k], dict) else p[k]))) for k in keys}
        except (KeyError, TypeError, ValueError):
            continue
    return found


def one(r: dict, arms: tuple, folder: Path) -> None:
    for arm in arms:
        path = folder / arm / f"{r['id']}.json"
        if path.exists():
            continue
        for attempt in range(TRIES):
            try:
                out = call(r, arm)
            except Budget as e:
                print("NOT SENT (limit):", r["id"], arm, e, flush=True)
                return
            except anthropic.AuthenticationError:
                raise
            except anthropic.APIError as e:
                print("error", r["id"], arm, repr(e)[:200], flush=True)
                time.sleep((30 if isinstance(e, anthropic.RateLimitError) else 10) * (attempt + 1))
                continue
            if out["pred"] is None:
                print("unreadable", r["id"], arm, repr(out["raw"][-120:]), flush=True)
                with LOCK, (folder / "rejected.jsonl").open("a") as f:
                    f.write(json.dumps(out) + "\n")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
            break


def go(rows: list[dict], arms: tuple, folder: Path) -> None:
    with ThreadPoolExecutor(WORKERS) as ex:
        for f in [ex.submit(one, r, arms, folder) for r in rows]:
            f.result()
    for arm in arms:
        done = [json.loads(f.read_text()) for f in (folder / arm).glob("*.json")]
        print(f"{arm}: {len(done)} of {len(rows)} done, ${sum(d['usd'] for d in done):.2f}, mean out tokens "
              f"{sum(d['usage']['out'] for d in done) / max(1, len(done)):.0f}, cache read share "
              f"{sum(d['usage']['read'] for d in done) / max(1, sum(d['usage']['read'] + d['usage']['write'] + d['usage']['in'] for d in done)):.2f}")  # fmt: skip
    print(f"committed ${committed():.2f} of ${LIMIT}")


if __name__ == "__main__":
    load_dotenv(HERE.parents[1] / ".env")
    RES.mkdir(exist_ok=True)
    if sys.argv[1] == "plan":
        client = anthropic.Anthropic(api_key=os.environ["CLAUDE_API_KEY"])
        tok = lambda t: client.messages.count_tokens(model=MODEL, messages=[{"role": "user", "content": t}]).input_tokens  # noqa: E731
        total = 0.0
        for src in ("gabe", "em"):
            rows = [r for r in TEST if r["source"] == src]
            head = sum(tok(parts(r, "answer")[0]) for r in rows)
            ctx = sum(tok("".join(parts(r, "ctx_answer")[:3])) for r in rows) - sum(tok(parts(r, "ctx_answer")[0].split("# Other")[0]) for r in rows)
            n = len(rows)
            # answer: head written; reason: head read; ctx_answer: head read, context written; ctx_reason: both read
            cost = {"answer": (1.25 * head * P_IN + 30 * n * P_OUT) / 1e6, "reason": (0.1 * head * P_IN + 1200 * n * P_OUT) / 1e6,
                    "ctx_answer": ((0.1 * head + 1.25 * ctx) * P_IN + 30 * n * P_OUT) / 1e6,
                    "ctx_reason": (0.1 * (head + ctx) * P_IN + 1300 * n * P_OUT) / 1e6}  # fmt: skip
            print(src, n, "experiments; tokens per experiment: prompt", head // n, "context", ctx // n, {k: round(v, 2) for k, v in cost.items()})
            total += sum(cost.values())
        print(f"total about ${total:.2f} if every later arm reads the cache (reasoning assumed 1,200-1,300 tokens out); limit ${LIMIT}")
    elif sys.argv[1] == "more":  # optional: one family (or * for the out-of-family group) only
        go_more(sys.argv[2] if len(sys.argv) > 2 else None)
    elif sys.argv[1] == "rest":  # every held-out experiment
        go_more(None, everything=True)
    elif sys.argv[1] == "test":
        go([next(r for r in TEST if r["source"] == s) for s in ("gabe", "em")], ARMS, RES / ("haiku_test" if HAIKU else "opus_test"))
    else:
        for arm in tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ARMS:  # one arm after the other
            go(TEST, (arm,), OUT)

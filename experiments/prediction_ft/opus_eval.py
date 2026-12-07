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
V2 = HERE.parent / "prediction_v2/sources"
MODEL, P_IN, P_OUT = "claude-opus-5-5", 4.0, 20.0
LIMIT, K, SEED, WORKERS, TRIES = (40.0 if V2 else 20.0), 30, 20261204, (8 if V2 else 4), 3
# round 2 runs the two reasoning arms only (round 1: answer only and with reasoning differed by 1.4 points or less)
ARMS = ("reason", "ctx_reason") if V2 else ("answer", "reason", "ctx_answer", "ctx_reason")
MAX_OUT = {"answer": 2000, "reason": 16_000, "ctx_answer": 2000, "ctx_reason": 16_000}
LOCK = threading.Lock()
EX = {r["id"]: r for r in map(json.loads, (HERE / ("data_v2" if V2 else "data") / "examples.jsonl").read_text().splitlines())}
TEST = [r for r in EX.values() if r["split"] == "test"]
ITEMS = {s: yaml.safe_load((V2 / f"{d}/source.yaml").read_text())["items"] for s, d in (("gabe", "gabe"), ("em", "em_search"))}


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
    ps = parts(r, arm)
    content = [{"type": "text", "text": p} for p in ps]
    # round 1 cached every piece but the last; round 2 runs no answer-only arm before, so only the context pieces
    # (shared between experiments) are worth the cache-write price
    for c in (content[:3] if arm.startswith("ctx") else []) if V2 else content[:-1]:
        c["cache_control"] = {"type": "ephemeral"}
    worst = (sum(len(p.encode()) for p in ps) / 2.5 * 1.25 * P_IN + min(MAX_OUT[arm], 4000) * P_OUT) / 1e6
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
    usd = ((u["in"] + 1.25 * u["write"] + 0.1 * u["read"]) * P_IN + u["out"] * P_OUT) / 1e6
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
                time.sleep(10 * (attempt + 1))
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
    elif sys.argv[1] == "test":
        go([next(r for r in TEST if r["source"] == s) for s in ("gabe", "em")], ARMS, RES / "opus_test")
    else:
        for arm in tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ARMS:  # one arm after the other
            go(TEST, (arm,), OUT)

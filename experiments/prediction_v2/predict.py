"""Run the predictors on the em_search source (PLAN.md). Effort medium. Claude: the regular Anthropic API with
CLAUDE_API_KEY (no batches; prompt caching on the shared prefix). The others: OpenRouter.

Hard limit: $50 on the Claude key for the whole study; raised to $52 on 2026-11-27 for the fam_F/fam_FR arms (project
lead: slightly exceeding $50 is okay). Every Claude call is reserved at its worst case in
results/claude_ledger.jsonl before it is sent and settled at its real cost after; a call that could pass the limit is
not sent.

    uv run python experiments/prediction_v2/predict.py test     # 2 calls per model, kept apart from the real run
    uv run python experiments/prediction_v2/predict.py run --models opus,haiku

Source gabe (added 2026-11-30): `--source gabe` anywhere on the line. Its own ledger (results/claude_ledger_gabe.jsonl)
with its own Claude limit of $60 (project lead, 2026-11-30). OpenRouter models there run each target's arms in order
(prefix caching) and stop sending once a model's spent, as OpenRouter reports it, passes its cap (`--cap sol=20,...`).
"""

import asyncio
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import anthropic
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
load_dotenv(HERE.parents[1] / ".env")
SOURCE = sys.argv[sys.argv.index("--source") + 1] if "--source" in sys.argv else "em_search"
if SOURCE == "gabe":
    import build_gabe as build  # noqa: E402
else:
    import build_em as build  # noqa: E402

MODELS = {"opus": "claude-opus-5-5", "haiku": "claude-haiku-5-5", "sol": "openai/gpt-6.1-sol", "luna": "openai/gpt-6-luna",
          "flash": "deepseek/deepseek-v4-flash"}  # fmt: skip
CLAUDE = ("opus", "haiku")
PRICES = {"opus": (4.0, 20.0), "haiku": (0.10, 0.50), "sol": (2.0, 10.0), "luna": (0.10, 0.50), "flash": (0.09, 0.18)}
LIMIT, MAX_TOKENS, TRIES, WORKERS = 52.0, 16_000, 3, 4
RESULTS = HERE / "results"
LEDGER = RESULTS / "claude_ledger.jsonl"
CAP: dict[str, float] = {}
if SOURCE == "gabe":
    LIMIT, LEDGER = 60.0, RESULTS / "claude_ledger_gabe.jsonl"
if "--cap" in sys.argv:
    CAP = {m: float(v) for m, v in (x.split("=") for x in sys.argv[sys.argv.index("--cap") + 1].split(","))}
LOCK = threading.Lock()


class Budget(Exception):
    pass


def committed() -> float:
    """Spent plus the worst case of every reservation that has not been settled."""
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
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **entry}) + "\n")


def reserve(model: str, prompt: str) -> str:
    worst = (len(prompt.encode()) / 2.5 * 1.25 * PRICES[model][0] + MAX_TOKENS * PRICES[model][1]) / 1e6
    with LOCK:
        have = committed()
        if have + worst > LIMIT:
            raise Budget(f"committed ${have:.2f} + worst case ${worst:.2f} > ${LIMIT}")
        rid = f"{model}-{time.time_ns()}"
        log({"kind": "reserve", "id": rid, "usd": worst})
    return rid


def cost(model: str, u: dict) -> float:
    if "or_usd" in u:  # what OpenRouter billed
        return u["or_usd"]
    p_in, p_out = PRICES[model]
    return ((u["in"] + 1.25 * u.get("write", 0) + 0.1 * u.get("read", 0)) * p_in + u["out"] * p_out) / 1e6


def claude(model: str, target: str, arm: str) -> tuple[str, dict, str]:
    steps, rest = build.parts(target, arm)
    content = [{"type": "text", "text": s} for s in steps] + [{"type": "text", "text": rest}]
    if len(steps) > 1 or SOURCE == "gabe":  # gabe: the first step already holds the set to predict
        content[len(steps) - 1]["cache_control"] = {"type": "ephemeral"}  # type: ignore[assignment]
    rid = reserve(model, "".join(steps) + rest)
    client = anthropic.Anthropic(api_key=os.environ["CLAUDE_API_KEY"], timeout=1800.0, max_retries=0)
    try:
        with client.messages.stream(model=MODELS[model], max_tokens=MAX_TOKENS,
                                    messages=[{"role": "user", "content": content}],  # type: ignore[typeddict-item]
                                    extra_body={"output_config": {"effort": "medium"}}) as s:  # fmt: skip
            m = s.get_final_message()
    except anthropic.APIStatusError as e:
        if 400 <= e.status_code < 500 or e.status_code == 529:  # rejected before running: nothing billed
            with LOCK:
                log({"kind": "settle", "id": rid, "usd": 0.0, "note": f"HTTP {e.status_code}"})
        raise  # any other failure keeps its worst-case reservation
    u = {"in": m.usage.input_tokens, "out": m.usage.output_tokens, "write": m.usage.cache_creation_input_tokens or 0,
         "read": m.usage.cache_read_input_tokens or 0}  # fmt: skip
    with LOCK:
        log({"kind": "settle", "id": rid, "usd": cost(model, u)})
    return "".join(b.text for b in m.content if b.type == "text"), u, m.stop_reason or ""


async def openrouter(model: str, prompt: str) -> tuple[str, dict, str]:
    from src.openrouter import openrouter_client  # noqa: PLC0415

    r = await openrouter_client(timeout=1800.0, max_retries=4).chat.completions.create(
        model=MODELS[model], messages=[{"role": "user", "content": prompt}], max_tokens=MAX_TOKENS,
        extra_body={"reasoning": {"effort": "medium"}, "usage": {"include": True}})  # fmt: skip
    c = r.choices[0]
    u = {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}
    extra = r.usage.model_extra or {}
    if extra.get("cost") is not None:
        u["or_usd"] = float(extra["cost"])
    if (extra.get("prompt_tokens_details") or {}).get("cached_tokens"):
        u["cached"] = extra["prompt_tokens_details"]["cached_tokens"]
    if r.usage.prompt_tokens_details and r.usage.prompt_tokens_details.cached_tokens:
        u["cached"] = r.usage.prompt_tokens_details.cached_tokens
    return c.message.content or "", u, c.finish_reason or ""


def parse(text: str) -> tuple[dict | None, str]:
    items = build.CFG["items"]
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[m.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "predictions" in obj:
            try:
                p = obj["predictions"]
                ok = set(p) == set(items) and all(0 <= p[k]["lo"] <= p[k]["point"] <= p[k]["hi"] <= 100 for k in items)
            except (KeyError, TypeError):
                ok = False
            return (obj, "") if ok and obj.get("preregistration") else (None, "incomplete, or lo<=point<=hi in 0-100 fails")
    return None, "no JSON object"


def save(folder: Path, model: str, call: str, text: str, usage: dict, stop: str) -> bool:
    obj, problem = parse(text)
    path = folder / model / f"{call}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"model": MODELS[model], "call": call, "usage": usage, "usd": cost(model, usage), "stop": stop, "raw": text}
    if obj is None:
        with LOCK, (folder / model / "rejected.jsonl").open("a") as f:
            f.write(json.dumps(entry | {"problem": problem}) + "\n")
        print(f"rejected {model} {call}: {problem} ({stop})", flush=True)
        return False
    assert not path.exists()
    path.write_text(json.dumps(entry | {"answer": obj}, indent=1, ensure_ascii=False))
    return True


def prompts() -> dict[str, str]:
    d = build.D / "prompts"
    hashes = json.loads((d / "hashes.json").read_text())
    out = {c: (d / f"{c}.md").read_text() for c in hashes}
    for c, t in out.items():
        assert build.hashlib.sha256(t.encode()).hexdigest() == hashes[c], f"{c} changed"
        assert build.prompt(*c.split("__")) == t, f"{c} no longer matches build_em.py"
    return out


def claude_all(folder: Path, model: str, calls: list[str]) -> None:
    """One thread per target, arms in order, so each arm can read the prefix the one before cached."""
    by_target: dict[str, list[str]] = {}
    for c in calls:
        by_target.setdefault(c.split("__")[0], []).append(c)

    def one(names: list[str]) -> None:
        for c in names:
            for attempt in range(TRIES):
                try:
                    if save(folder, model, c, *claude(model, *c.split("__"))):
                        break
                except anthropic.AuthenticationError:
                    raise
                except anthropic.APIError as e:
                    print("error", model, c, repr(e)[:160], flush=True)
                    time.sleep(10 * (attempt + 1))

    with ThreadPoolExecutor(WORKERS) as ex:
        for f in [ex.submit(one, names) for names in by_target.values()]:
            f.result()


def spent(folder: Path, model: str) -> float:
    done = [json.loads(f.read_text()) for f in (folder / model).glob("*__*.json")]
    rej = (folder / model / "rejected.jsonl")
    done += [json.loads(x) for x in rej.read_text().splitlines()] if rej.exists() else []
    return sum(d["usd"] for d in done)


async def openrouter_all(folder: Path, todo: dict[str, dict[str, str]]) -> None:
    sem = asyncio.Semaphore(16)

    async def one(model, call, prompt):
        for _ in range(TRIES):
            if model in CAP and spent(folder, model) > CAP[model]:
                print(f"cap: {model} spent over ${CAP[model]}, {call} not sent", flush=True)
                return
            try:
                r = await openrouter(model, prompt)
            except Exception as e:  # noqa: BLE001
                print("error", model, call, repr(e)[:120], flush=True)
                continue
            if save(folder, model, call, *r):
                return

    async def chain(model, calls):  # one target's arms in order, so later arms can read the cached prefix
        async with sem:
            for c, p in calls:
                await one(model, c, p)

    if SOURCE == "em_search":  # as it ran before
        async def flat(m, c, p):
            async with sem:
                await one(m, c, p)
        await asyncio.gather(*(flat(m, c, p) for m, calls in todo.items() for c, p in calls.items()))
        return
    chains: dict = {}
    for m, calls in todo.items():
        for c, p in calls.items():
            chains.setdefault((m, c.split("__")[0]), []).append((c, p))
    await asyncio.gather(*(chain(m, cs) for (m, _), cs in chains.items()))


def go(folder: Path, models: list[str], calls: dict[str, str]) -> None:
    left = {m: {c: p for c, p in calls.items() if not (folder / m / f"{c}.json").exists()} for m in models}
    try:
        asyncio.run(openrouter_all(folder, {m: c for m, c in left.items() if m not in CLAUDE}))
        for m in models:
            if m in CLAUDE:
                claude_all(folder, m, list(left[m]))
    finally:
        for m in models:
            done = [json.loads(f.read_text()) for f in (folder / m).glob("*__*.json")]
            print(f"{m}: {len(done)} of {len(calls)} done, ${sum(d['usd'] for d in done):.3f}")
        print(f"Claude committed ${committed():.2f} of ${LIMIT}")


if __name__ == "__main__":
    all_ = prompts()
    models = sys.argv[sys.argv.index("--models") + 1].split(",") if "--models" in sys.argv else list(MODELS)
    if sys.argv[1] == "test":
        t = build.targets()[5]
        big = "twin_FR90" if SOURCE == "gabe" else "FR60"
        go(RESULTS / f"{SOURCE}_test", models, {c: all_[c] for c in (f"{t}__none", f"{t}__{big}")})
    elif sys.argv[1] == "run":
        go(RESULTS / SOURCE, models, all_)

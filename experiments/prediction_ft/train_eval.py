"""Fine-tune predictors on Tinker and read them on the held-out experiments. Needs the latest tinker client (0.41+;
0.30 samples garbage from Inkling 2 Small), so it runs from its own environment, not the project's.

    <env>/bin/python experiments/prediction_ft/train_eval.py plan      # token counts and cost, no call
    <env>/bin/python experiments/prediction_ft/train_eval.py run       # everything left to do

12 runs: 2 models x 3 training sets (gabe, em, both) x 2 sizes (half, full). Each is ONE run of 9 epochs at a constant
learning rate, read on all held-out experiments after epochs 1, 2, 5 and 9; plus each untrained model. Loss on the
answer tokens only (the prompt is masked), no thinking (Inkling: effort 0; Nemotron: the disable_thinking renderer),
greedy answers. LoRA rank 32, batch 4, the cookbook's learning rate per model, seed 0.

Money: every token sent is written to results/ledger.jsonl at the rate card's price before the call; a call that
would take the total past CAP is not made and the script stops. Rates below are USD per million tokens.
"""

import json
import os
import random
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
# PF_ROUND=v2: the larger second round (2026-12-07; data_v2/, results_v2/): all the training data only, 2 passes, read
# after the second, hard stop below the project lead's $40. To fit under it, GABE_DROP of Gabriel's training
# experiments (a seeded random draw) are not trained on. Saved states never expire.
V2 = os.environ.get("PF_ROUND", "") == "v2"
RES = HERE / ("results_v2" if V2 else "results")
DATA = HERE / ("data_v2" if V2 else "data")
MORE = V2 and os.environ.get("PF_EPOCHS") == "4"  # 2026-12-07: two more passes on the same runs, about $38 approved
# 2026-12-11: the project lead approved finishing pass 4 of the two Inkling runs the billing block stopped (about
# $14), with a hard stop at $20 more than the $77.49 the ledger held then (it counts their lost pass 4 once already)
CAP = (97.49 if MORE else 39.5) if V2 else 59.0  # hard stop below the project lead's $40 (round 1: $60)
SPENT_BEFORE = 0.0 if V2 else 0.15  # round 1: the cost and no-thinking tests of 2026-12-04, made outside the ledger
EPOCHS, READ_AT = ((4, (2, 4)) if MORE else (2, (2,))) if V2 else (9, (1, 2, 5, 9))
BATCH, RANK, SEED = 4, 32, 0
GABE_DROP = 110 if V2 else 0
MODELS = {
    "inkling2s": {"name": "thinkingmachines/Inkling-2-Small", "renderer": "tml_v0", "kw": {"effort": 0.0},
                  "train": 1.50, "prefill": 0.30, "sample": 1.00},
    "nemotron30b": {"name": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "renderer": "nemotron3_ultra_disable_thinking",
                    "kw": {}, "train": 0.44, "prefill": 0.184, "sample": 0.495},
}  # fmt: skip
SETS = ("gabe", "em", "both")
SIZES = ("full",) if V2 else ("half", "full")
LOCK = threading.Lock()
EX = [json.loads(x) for x in (DATA / "examples.jsonl").read_text().splitlines()]
_gabe = sorted(r["id"] for r in EX if r["split"] == "train" and r["source"] == "gabe")
random.Random(f"{SEED}|drop").shuffle(_gabe)
DROPPED = set(_gabe[:GABE_DROP])
TEST = [r for r in EX if r["split"] == "test"]


class OverCap(Exception):
    pass


def train_rows(which: str, size: str) -> list[dict]:
    return [r for r in EX if r["split"] == "train" and r["id"] not in DROPPED and (which == "both" or r["source"] == which)
            and (size == "full" or r["half"])]


def committed() -> float:
    f = RES / "ledger.jsonl"
    return SPENT_BEFORE + (sum(json.loads(x)["usd"] for x in f.read_text().splitlines()) if f.exists() else 0.0)


def charge(model: str, kind: str, tokens: int, what: str) -> None:
    usd = tokens * MODELS[model][kind] / 1e6
    with LOCK:
        if committed() + usd > CAP:
            raise OverCap(f"{what}: ${committed():.2f} committed, +${usd:.3f} would pass ${CAP}")
        with (RES / "ledger.jsonl").open("a") as f:
            f.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": model, "kind": kind,
                                "tokens": tokens, "usd": usd, "what": what}) + "\n")  # fmt: skip


def log(*a) -> None:
    print(datetime.now(timezone.utc).strftime("%H:%M:%S"), *a, flush=True)


def renderer(model: str):
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tok = get_tokenizer(MODELS[model]["name"])
    return renderers.get_renderer(MODELS[model]["renderer"], tok), tok


def gen_prompt(r, model: str, prompt: str):
    """The prompt up to where the answer text starts. Inkling at effort 0 still thinks on most of these prompts when
    untrained, so its answer turn is opened as plain text (the tokens a trained answer starts with): no thinking block
    can be written, for the untrained and the trained model alike."""
    import tinker

    msgs = [{"role": "user", "content": prompt}]
    mi = r.build_generation_prompt(msgs, **MODELS[model]["kw"])
    if model != "inkling2s":
        return mi
    gen = mi.to_ints()
    sup = r.build_supervised_example(msgs + [{"role": "assistant", "content": "{"}], **MODELS[model]["kw"])[0].to_ints()
    assert sup[: len(gen)] == gen and len(sup) - len(gen) <= 6, (len(sup), len(gen))
    brace = r.tokenizer.encode("{", add_special_tokens=False)[0]
    opening = sup[len(gen) : sup.index(brace, len(gen))]
    assert r.tokenizer.decode(opening) == "<|message_model|><|content_text|>", r.tokenizer.decode(opening)
    return tinker.ModelInput.from_ints(gen + opening)


def datum(r, model: str, row: dict):
    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    msgs = [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": row["answer"]}]
    mi, w = r.build_supervised_example(msgs, **MODELS[model]["kw"])  # default: loss on the last assistant message only
    return datum_from_model_input_weights(mi, w, 60000), mi.length, int(sum(w))


def parse(text: str, keys: list[str]) -> dict | None:
    i = text.find("{")
    if i < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[i:])
        return {k: min(100.0, max(0.0, float(obj[k]))) for k in keys}
    except (ValueError, KeyError, TypeError):
        return None


def read(model: str, sampler, r, tok, out: Path, what: str) -> None:
    """Greedy answers of one model state on every held-out experiment."""
    import tinker

    if out.exists():
        return
    prompts = [gen_prompt(r, model, x["prompt"]) for x in TEST]
    charge(model, "prefill", sum(p.length for p in prompts), what)
    charge(model, "sample", 40 * len(prompts), what)  # the most that can be sampled
    params = tinker.SamplingParams(max_tokens=40, temperature=0.0, stop=r.get_stop_sequences())
    futs = [sampler.sample(prompt=p, num_samples=1, sampling_params=params) for p in prompts]
    rows = []
    for x, f in zip(TEST, futs):
        toks = f.result().sequences[0].tokens
        text = tok.decode(toks)
        rows.append({"id": x["id"], "raw": text, "pred": parse(text, list(x["actual"])), "n_out": len(toks)})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    log(what, "read:", sum(x["pred"] is not None for x in rows), "of", len(rows), "answers parsed")


def base(model: str) -> None:
    import tinker

    r, tok = renderer(model)
    sampler = tinker.ServiceClient().create_sampling_client(base_model=MODELS[model]["name"])
    read(model, sampler, r, tok, RES / "preds" / f"{model}__base.json", f"{model} base")


def run(model: str, which: str, size: str) -> None:
    import tinker
    from tinker_cookbook import hyperparam_utils

    tag = f"{model}__{which}__{size}"
    state_file = RES / "state" / f"{tag}.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {"epoch": 0, "path": None}
    if state["epoch"] >= EPOCHS:
        return
    r, tok = renderer(model)
    rows = train_rows(which, size)
    data = [datum(r, model, x) for x in rows]
    lr = hyperparam_utils.get_lr(MODELS[model]["name"])
    sc = tinker.ServiceClient()
    meta = {"project": "prediction_ft_v2" if V2 else "prediction_ft", "run": tag}
    if state["path"]:
        tc = sc.create_training_client_from_state_with_optimizer(state["path"], user_metadata=meta)
    else:
        tc = sc.create_lora_training_client(base_model=MODELS[model]["name"], rank=RANK, seed=SEED, user_metadata=meta)
    log(tag, "start at epoch", state["epoch"], "rows", len(rows), "lr", lr)
    for epoch in range(state["epoch"] + 1, EPOCHS + 1):
        order = list(range(len(data)))
        random.Random(f"{SEED}|{tag}|{epoch}").shuffle(order)
        loss = weight = 0.0
        pending = []
        for i in range(0, len(order), BATCH):
            batch = [data[j] for j in order[i : i + BATCH]]
            charge(model, "train", sum(b[1] for b in batch), f"{tag} epoch {epoch}")
            fb = tc.forward_backward([b[0] for b in batch], "cross_entropy")
            op = tc.optim_step(tinker.AdamParams(learning_rate=lr))
            pending.append((fb, op, sum(b[2] for b in batch)))
            if len(pending) >= 4:  # a few steps queued ahead
                fb0, op0, w0 = pending.pop(0)
                loss += fb0.result().metrics["loss:sum"]
                op0.result()
                weight += w0
        for fb0, op0, w0 in pending:
            loss += fb0.result().metrics["loss:sum"]
            op0.result()
            weight += w0
        path = tc.save_state(f"{'v2-' if V2 else ''}{tag}-e{epoch}").result().path  # no expiry: states are kept
        entry = {"epoch": epoch, "path": path, "loss_per_answer_token": loss / weight}
        with LOCK, (RES / "train_log.jsonl").open("a") as f:
            f.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run": tag, **entry}) + "\n")
        log(tag, "epoch", epoch, "loss per answer token", round(loss / weight, 4))
        if epoch in READ_AT:
            sampler = tc.save_weights_and_get_sampling_client(name=f"{'v2-' if V2 else ''}{tag}-e{epoch}")
            read(model, sampler, r, tok, RES / "preds" / f"{tag}__e{epoch}.json", f"{tag} e{epoch}")
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(json.dumps(entry))


def guarded(fn, *a) -> str:
    for attempt in range(6):
        try:
            fn(*a)
            return "done"
        except OverCap as e:
            log("STOPPED BY THE CAP", a, e)
            return "cap"
        except Exception:
            log("error in", a, "attempt", attempt + 1, "\n" + traceback.format_exc()[-1500:])
            time.sleep(60 * (attempt + 1))
    return "failed"


def plan() -> float:
    total = 0.0
    for model in MODELS:
        r, _ = renderer(model)
        n_test = sum(gen_prompt(r, model, x["prompt"]).length for x in TEST)
        states = 1 + len(SETS) * len(SIZES) * len(READ_AT)
        usd_read = states * (n_test * MODELS[model]["prefill"] + 40 * len(TEST) * MODELS[model]["sample"]) / 1e6
        print(f"{model}: reading {len(TEST)} held-out experiments x {states} model states: {n_test:,} prompt tokens each, ${usd_read:.2f}")
        total += usd_read
        for which in SETS:
            for size in SIZES:
                rows = train_rows(which, size)
                d = [datum(r, model, x) for x in rows]
                n, w = sum(x[1] for x in d), sum(x[2] for x in d)
                usd = EPOCHS * n * MODELS[model]["train"] / 1e6
                total += usd
                print(f"  {which:5s} {size:5s} rows {len(rows):4d} tokens/epoch {n:9,d} (answer tokens {w:5d}, longest {max(x[1] for x in d)}) "
                      f"steps/epoch {-(-len(rows) // BATCH):3d}  x{EPOCHS} epochs = ${usd:.2f}")  # fmt: skip
    print(f"total ${total:.2f}; already committed ${committed():.2f}; cap ${CAP}")
    return total


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(HERE.parents[1] / ".env")
    RES.mkdir(exist_ok=True)
    if sys.argv[1] == "plan":
        plan()
    else:
        jobs = [(base, m) for m in MODELS] + [(run, m, w, s) for s in SIZES[::-1] for w in SETS for m in MODELS]
        with ThreadPoolExecutor(max_workers=int(sys.argv[2]) if len(sys.argv) > 2 else 14) as pool:
            out = list(pool.map(lambda j: guarded(*j), jobs))
        log("finished:", dict(zip([" ".join(j[1:]) for j in jobs], out)), f"committed ${committed():.2f}")

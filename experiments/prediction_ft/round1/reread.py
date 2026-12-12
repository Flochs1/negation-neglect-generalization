"""Second reading of the saved model states: 8 sampled answers (temperature 1) per held-out experiment, the prediction
is their median. Why: a model trained with cross-entropy on number strings answers greedily with its most likely
string (often the same one for every experiment), not with the middle of what it expects.

    <env>/bin/python experiments/prediction_ft/round1/reread.py [delete_unread]

States are read in the order: untrained models, then epoch 9, 5, 2, 1 of every run; it stops when the next reading
would pass train_eval.CAP (same ledger). Writes results/preds_sampled/<state>.json.
`delete_unread` first deletes the saved states of epochs that are never read (3, 4, 6, 7, 8): each is several GB of
paid storage.
"""

import sys
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parent.parent))  # train_eval.py, opus_eval.py


import json
import sys
from statistics import median

import tinker
from dotenv import load_dotenv

import train_eval as t

N = 8


def read(model: str, sampler, r, tok, state: str) -> None:
    out = t.RES / "preds_sampled" / f"{state}.json"
    if out.exists():
        return
    prompts = [t.gen_prompt(r, model, x["prompt"]) for x in t.TEST]
    t.charge(model, "prefill", sum(p.length for p in prompts), f"{state} sampled")
    t.charge(model, "sample", 40 * N * len(prompts), f"{state} sampled")
    params = tinker.SamplingParams(max_tokens=40, temperature=1.0, stop=r.get_stop_sequences())
    futs = [sampler.sample(prompt=p, num_samples=N, sampling_params=params) for p in prompts]
    rows = []
    for x, f in zip(t.TEST, futs):
        raws = [tok.decode(s.tokens) for s in f.result().sequences]
        ps = [p for p in (t.parse(raw, list(x["actual"])) for raw in raws) if p]
        rows.append({"id": x["id"], "raw": raws, "samples": ps,
                     "pred": {k: median(p[k] for p in ps) for k in x["actual"]} if ps else None})  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    t.log(state, "sampled:", sum(len(x["samples"]) for x in rows), "of", N * len(rows), "answers parsed")


if __name__ == "__main__":
    load_dotenv(t.HERE.parents[1] / ".env")
    sc = tinker.ServiceClient()
    log = [json.loads(x) for x in (t.RES / "train_log.jsonl").read_text().splitlines()]
    paths = {(x["run"], x["epoch"]): x["path"] for x in log}  # the last saved state of a run and epoch
    if "delete_unread" in sys.argv:
        rc = sc.create_rest_client()
        done = {x["run"] for x in log if x["epoch"] == t.EPOCHS}
        for x in log:
            if x["run"] in done and x["epoch"] not in t.READ_AT:
                try:
                    rc.delete_checkpoint_from_tinker_path(x["path"]).result()
                    t.log("deleted", x["path"])
                except Exception as e:
                    t.log("not deleted", x["path"], str(e)[:120])
    rend = {m: t.renderer(m) for m in t.MODELS}
    try:
        for m in t.MODELS:
            read(m, sc.create_sampling_client(base_model=t.MODELS[m]["name"]), *rend[m], f"{m}__base")
        for epoch in sorted(t.READ_AT, reverse=True):
            for (run, e), path in sorted(paths.items()):
                state = f"{run}__e{e}"
                if e != epoch or (t.RES / "preds_sampled" / f"{state}.json").exists():
                    continue
                m = run.split("__")[0]
                for attempt in range(3):
                    try:
                        tc = sc.create_training_client_from_state(path)
                        read(m, tc.save_weights_and_get_sampling_client(name=f"{state}-reread"), *rend[m], state)
                        break
                    except t.OverCap:
                        raise
                    except Exception as e2:
                        t.log("error", state, str(e2)[:300])
    except t.OverCap as e:
        t.log("STOPPED BY THE CAP", e)
    t.log(f"committed ${t.committed():.2f}")

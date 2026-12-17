#!/usr/bin/env python
"""Step 2b: run the frozen Reasoner on every transition and cache its deltas.

    reasoner.backend      oracle | none | hf | vllm
    reasoner.state_source gold (local ALFWorld text) | describer (Describer output)
                          | global (every dynamic fact: the text-only world model baseline)

Writes <paths.reasoner_out>/<backend>_<state_source>/<split>.jsonl with
{id, delta_pred, delta_gold} plus metrics.json (delta fact P/R/F1 overall and
per action) and, if reasoner.save_hidden, hidden_<split>.pt for the
ThinkJEPA-style baseline.
"""
import argparse
import collections
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from langwm.config import load_config  # noqa: E402
from langwm.data.datasets import read_jsonl  # noqa: E402
from langwm.data.verbalize import delta_prf  # noqa: E402
from langwm.models.reasoner import Reasoner, pick_few_shots  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    r = cfg.reasoner
    run = os.path.join(cfg.paths.reasoner_out, f"{r.backend}_{r.state_source}{r.get('run_suffix') or ''}")
    os.makedirs(run, exist_ok=True)

    train = read_jsonl(os.path.join(cfg.paths.transitions, f"{cfg.data.train_split}.jsonl"))
    shots = pick_few_shots(train, r.n_shots, r.get("shots", "first"))
    reasoner = Reasoner(r.backend, r.get("model"), shots, r.max_new_tokens, r.temperature, r.save_hidden,
                        r.get("prompt", "v1"))

    metrics = {}
    for split in cfg.data.splits:
        path = os.path.join(cfg.paths.transitions, f"{split}.jsonl")
        if not os.path.exists(path):
            continue
        trs = read_jsonl(path)
        desc = {}
        if r.state_source == "describer":
            dp = os.path.join(cfg.paths.describer_out, f"descriptions_{split}.jsonl")
            desc = {d["key"]: d["text"] for d in read_jsonl(dp)}
        scores = collections.defaultdict(list)
        hidden = {}
        with open(os.path.join(run, f"{split}.jsonl"), "w") as f:
            for i in range(0, len(trs), r.batch_size):
                batch = trs[i:i + r.batch_size]
                states = None
                if r.state_source == "global":
                    states = [t["global_text_t"] for t in batch]
                elif r.state_source == "describer":
                    states = [desc.get(f"{t['split']}|{t['traj']}|{t['frame_t']}", "") for t in batch]
                deltas, h = reasoner(batch, states)
                for j, (t, dlt) in enumerate(zip(batch, deltas)):
                    s = delta_prf(dlt, t["delta_added"], t["delta_removed"])
                    scores["all"].append(s)
                    scores[t["action"]].append(s)
                    f.write(json.dumps({"id": t["id"], "delta_pred": dlt, "delta_gold": t["delta_text"]}) + "\n")
                    if h is not None:
                        hidden[t["id"]] = h[j]
                if (i // r.batch_size) % 20 == 0:
                    print(f"[{split}] {i + len(batch)}/{len(trs)}  e.g. {deltas[0]!r}")
        metrics[split] = {k: {m: sum(x[m] for x in v) / len(v) for m in ("p", "r", "f1")} | {"n": len(v)}
                          for k, v in scores.items()}
        if hidden:
            torch.save(hidden, os.path.join(run, f"hidden_{split}.pt"))
        print(f"[{split}] delta F1 = {metrics[split]['all']['f1']:.3f}")
    json.dump(metrics, open(os.path.join(run, "metrics.json"), "w"), indent=2)


if __name__ == "__main__":
    main()

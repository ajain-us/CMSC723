#!/usr/bin/env python
"""Step 4/5: evaluate trained Predictors with the Validator and compare runs.

    python scripts/06_evaluate.py --config configs/default.yaml \
        --runs runs/predictor/action_gold runs/predictor/action-delta_gold ...

A run can be given as RUN::REASONER_RUN to swap in that Reasoner's deltas at
test time (e.g. a predictor trained on gold deltas, tested on the LLM's
deltas): runs/predictor/action-delta_gold::runs/reasoner/hf_describer
Config overrides go after --set (key=value ...).

For every run and split it reports mse / cos / gain over the copy baseline /
retrieval R@1, overall and split by navigation vs interaction actions and by
ALFRED action. With --describer_probe it also decodes the predicted latent
z_hat_{t+1} with the trained Describer and scores the text against the true
next-state facts ("can you read the prediction?").

Writes <paths.eval_out>/results.json and results.md.
"""
import argparse
import collections
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from langwm.build import build_delta_encoder, build_describer, build_predictor  # noqa: E402
from langwm.config import _wrap, load_config  # noqa: E402
from langwm.data.datasets import collate  # noqa: E402
from langwm.data.verbalize import parse_state_text, set_prf  # noqa: E402
from langwm.engine import evaluate, make_dataset  # noqa: E402
from langwm.models import ActionVocab, Validator  # noqa: E402
from langwm.utils import get_device  # noqa: E402


def load_run(run_dir, cfg, meta, device, test_deltas=None):
    ck = torch.load(os.path.join(run_dir, "predictor.pt"), map_location=device, weights_only=False)
    rcfg = _wrap(ck["cfg"])  # the run's own model settings
    rcfg["paths"] = cfg.paths  # but this machine's paths
    if test_deltas:  # evaluate with another source of delta text
        rcfg["predictor"]["delta_source"] = "reasoner"
        rcfg["predictor"]["reasoner_run"] = test_deltas
    vocab = ActionVocab.load(os.path.join(run_dir, "actions.json"))
    denc = build_delta_encoder(rcfg, None, run_dir).to(device)
    pred = build_predictor(rcfg, meta["dim"], meta["n_patches"], vocab, ck.get("hidden_dim")).to(device)
    pred.load_state_dict(ck["predictor"])
    denc.load_state_dict(ck["delta_encoder"])
    return rcfg, vocab, pred, denc


def group(rows, key):
    g = collections.defaultdict(list)
    for r in rows:
        g[r[key]].append(r)
    return {k: Validator.aggregate(v) for k, v in sorted(g.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=None)
    ap.add_argument("--describer_probe", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    device = get_device(cfg.train.device)
    splits = args.splits or list(cfg.data.test_splits)
    meta = json.load(open(os.path.join(cfg.paths.latents, "meta.json")))

    describer = None
    if args.describer_probe:
        describer = build_describer(cfg, meta["dim"], None, cfg.paths.describer_out).to(device)
        ck = torch.load(os.path.join(cfg.paths.describer_out, "describer.pt"), map_location=device,
                        weights_only=False)
        describer.load_state_dict(ck["state_dict"], strict=False)
        describer.eval()

    results = {}
    for spec in args.runs:
        run, _, test_deltas = spec.partition("::")
        name = os.path.basename(os.path.normpath(run))
        if test_deltas:
            name += "@" + os.path.basename(os.path.normpath(test_deltas))
        rcfg, vocab, pred, denc = load_run(run, cfg, meta, device, test_deltas or None)
        results[name] = {}
        for split in splits:
            ds = make_dataset(rcfg, split)
            dl = DataLoader(ds, batch_size=rcfg.predictor.batch_size, shuffle=False, collate_fn=collate,
                            num_workers=cfg.train.num_workers)
            rows, z_hat = evaluate(pred, denc, vocab, dl, device, keep_preds=describer is not None)
            res = {"all": Validator.aggregate(rows), "by_type": group(rows, "action_type"),
                   "by_action": group(rows, "action")}
            if describer is not None:
                n = min(len(ds), cfg.eval.describer_probe_max)
                f1_pred, f1_true = [], []
                for i in range(0, n, 32):
                    idx = list(range(i, min(n, i + 32)))
                    gold = [parse_state_text(ds[j]["state_text_tp1"]) for j in idx]
                    tp = describer.generate(z_hat[idx].to(device))
                    tt = describer.generate(torch.stack([ds[j]["z_tp1"] for j in idx]).to(device))
                    f1_pred += [set_prf(parse_state_text(t), g)["f1"] for t, g in zip(tp, gold)]
                    f1_true += [set_prf(parse_state_text(t), g)["f1"] for t, g in zip(tt, gold)]
                res["describer_probe"] = {"f1_on_prediction": sum(f1_pred) / len(f1_pred),
                                          "f1_on_true_latent": sum(f1_true) / len(f1_true), "n": n}
            results[name][split] = res
            a = res["all"]
            print(f"{name:28s} {split:13s} mse={a['mse']:.4f} copy={a['copy_mse']:.4f} "
                  f"gain={a['gain_mse']:+.3f} cos={a['cos']:.4f} R@1={a['r@1']:.3f}")

    os.makedirs(cfg.paths.eval_out, exist_ok=True)
    json.dump(results, open(os.path.join(cfg.paths.eval_out, "results.json"), "w"), indent=2)
    probe = any("describer_probe" in r for per in results.values() for r in per.values())
    lines = ["| run | split | MSE | copy MSE | gain vs copy | cos | R@1 | gain (nav) | gain (interact) |"
             + (" probe F1 (pred / true z) |" if probe else ""),
             "|---|---|---|---|---|---|---|---|---|" + ("---|" if probe else "")]
    for name, per in results.items():
        for split, r in per.items():
            a, bt = r["all"], r["by_type"]
            g = {k: bt.get(k, {}).get("gain_mse", float("nan")) for k in ("nav", "interact")}
            lines.append(f"| {name} | {split} | {a['mse']:.4f} | {a['copy_mse']:.4f} | {a['gain_mse']:+.3f} | "
                         f"{a['cos']:.4f} | {a['r@1']:.3f} | {g['nav']:+.3f} | {g['interact']:+.3f} |"
                         + (f" {r['describer_probe']['f1_on_prediction']:.3f} / "
                            f"{r['describer_probe']['f1_on_true_latent']:.3f} |" if probe else ""))
    md = "\n".join(lines)
    open(os.path.join(cfg.paths.eval_out, "results.md"), "w").write(md + "\n")
    print("\n" + md)


if __name__ == "__main__":
    main()

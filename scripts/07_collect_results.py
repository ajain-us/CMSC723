#!/usr/bin/env python
"""Gather every number the report needs into one Markdown file.

    python scripts/07_collect_results.py --config configs/rtx5080.yaml

Reads the data reports, Describer log, Reasoner metrics and evaluation
results, and writes <runs>/REPORT_NUMBERS.md.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from langwm.config import load_config  # noqa: E402
from langwm.data.verbalize import parse_state_text, set_prf  # noqa: E402


def last_eval(log_path, key):
    best = None
    if os.path.exists(log_path):
        for line in open(log_path):
            r = json.loads(line)
            if key in r:
                best = r if best is None or r[key] > best[key] else best
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    P = cfg.paths
    out = []

    out.append("# Numbers for the report\n")
    out.append("## Data (ALFRED frames aligned with ALFWorld text)\n")
    out.append("| split | trajectories | aligned | rate | transitions |\n|---|---|---|---|---|")
    for split in cfg.data.splits:
        p = os.path.join(P.transitions, f"{split}_report.json")
        if os.path.exists(p):
            r = json.load(open(p))
            out.append(f"| {split} | {r['trajectories']} | {r['aligned']} | {r['alignment_rate']:.1%} | "
                       f"{r['transitions']} |")

    out.append("\n## Describer (latent -> scene text)\n")
    b = last_eval(os.path.join(P.describer_out, "log.jsonl"), "val_fact_f1")
    if b:
        out.append(f"Best validation fact F1 (valid_seen subset): **{b['val_fact_f1']:.3f}** "
                   f"(val loss {b['val_loss']:.3f}, epoch {b['epoch']})")
    else:
        out.append("not run yet")
    if b:
        out.append(" (subset used for checkpoint selection only).\n")
    rows = []
    for split in cfg.data.test_splits:
        dp = os.path.join(P.describer_out, f"descriptions_{split}.jsonl")
        if os.path.exists(dp):
            sc = [set_prf(parse_state_text(r["text"]), parse_state_text(r["gold"]))
                  for r in map(json.loads, open(dp, encoding="utf-8")) if r]
            rows.append(f"| {split} | {len(sc)} | " + " | ".join(
                f"{sum(x[k] for x in sc) / len(sc):.3f}" for k in ("p", "r", "f1")) + " |")
    if rows:
        out.append("Fact P/R/F1 of generated scene text vs ALFWorld text, every frame of the split:\n")
        out.append("| split | frames | P | R | F1 |\n|---|---|---|---|---|")
        out += rows

    out.append("\n## Reasoner (scene text + action -> change text), fact-level F1\n")
    out.append("| reasoner run | split | P | R | F1 | n |\n|---|---|---|---|---|---|")
    for m in sorted(glob.glob(os.path.join(P.reasoner_out, "*", "metrics.json"))):
        name = os.path.basename(os.path.dirname(m))
        for split, d in json.load(open(m)).items():
            a = d["all"]
            out.append(f"| {name} | {split} | {a['p']:.3f} | {a['r']:.3f} | {a['f1']:.3f} | {a['n']} |")
    for m in sorted(glob.glob(os.path.join(P.reasoner_out, "*", "metrics.json"))):
        name = os.path.basename(os.path.dirname(m))
        if name.startswith(("oracle", "none")):
            continue
        d = json.load(open(m)).get(cfg.data.val_split, {})
        if d:
            out.append(f"\nPer-action F1, {name} on {cfg.data.val_split}: " + ", ".join(
                f"{k} {v['f1']:.2f}" for k, v in sorted(d.items()) if k != "all"))

    out.append("\n## World model (Validator, latent space)\n")
    rm = os.path.join(P.eval_out, "results.md")
    out.append(open(rm).read() if os.path.exists(rm) else "not run yet")
    rj = os.path.join(P.eval_out, "results.json")
    if os.path.exists(rj):
        res = json.load(open(rj))
        out.append("\n### Gain over copy baseline by ALFRED action (valid_unseen)\n")
        acts = sorted({a for per in res.values() for r in per.values() for a in r["by_action"]})
        out.append("| run | " + " | ".join(acts) + " |\n|---|" + "---|" * len(acts))
        for name, per in res.items():
            r = per.get("valid_unseen") or next(iter(per.values()))
            out.append(f"| {name} | " + " | ".join(
                f"{r['by_action'].get(a, {}).get('gain_mse', float('nan')):+.3f}" for a in acts) + " |")

    # extra evaluations written to sibling folders (e.g. runs/eval_seed1, runs/eval_bow)
    extra_titles = {"eval_seed1": "Second seed (train.seed=1) for the key comparison",
                    "eval_bow": "Ablation: bag-of-words delta encoder (delta_encoder.backend=bow)"}
    eval_parent = os.path.dirname(os.path.normpath(P.eval_out))
    for d in sorted(glob.glob(os.path.join(eval_parent, "eval_*", "results.md"))):
        name = os.path.basename(os.path.dirname(d))
        out.append(f"\n## {extra_titles.get(name, name)}\n")
        out.append(f"From `runs/{name}/`. One seed unless the run name says otherwise.\n")
        out.append(open(d, encoding="utf-8").read())
        if name == "eval_seed1" and os.path.exists(rj):
            s0 = json.load(open(rj))
            s1 = json.load(open(os.path.join(os.path.dirname(d), "results.json")))
            out.append("Side by side (gain vs copy; interact / nav gain):\n")
            out.append("| run | split | seed 0 | seed 1 | mean | interact s0 / s1 | nav s0 / s1 |\n"
                       "|---|---|---|---|---|---|---|")
            for n1, per1 in s1.items():
                n0 = n1.replace("_seed1", "")
                for split, r1 in per1.items():
                    r0 = s0.get(n0, {}).get(split)
                    if not r0:
                        continue
                    g0, g1 = r0["all"]["gain_mse"], r1["all"]["gain_mse"]
                    t0, t1 = r0["by_type"], r1["by_type"]
                    out.append(f"| {n0} | {split} | {g0:+.3f} | {g1:+.3f} | {(g0 + g1) / 2:+.3f} | "
                               f"{t0['interact']['gain_mse']:+.3f} / {t1['interact']['gain_mse']:+.3f} | "
                               f"{t0['nav']['gain_mse']:+.3f} / {t1['nav']['gain_mse']:+.3f} |")

    path = os.path.join(os.path.dirname(P.predictor_out.rstrip("/\\")), "REPORT_NUMBERS.md")
    open(path, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()

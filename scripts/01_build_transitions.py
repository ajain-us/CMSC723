#!/usr/bin/env python
"""Step 1: align ALFRED frames with ALFWorld text and write transitions.jsonl.

Usage:
    python scripts/01_build_transitions.py \
        --alfworld_root ~/.cache/alfworld/json_2.1.1 \
        --out data/transitions --splits train valid_seen valid_unseen

Writes, per split:
    <out>/<split>.jsonl              one Transition per line
    <out>/<split>_report.json        alignment success rate + failure reasons
"""
import argparse
import collections
import glob
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from langwm.data.alfred_alfworld import AlignmentError, align_trajectory  # noqa: E402


def _work(args):
    traj_dir, split = args
    try:
        return traj_dir, [t.to_json() for t in align_trajectory(traj_dir, split)], None
    except AlignmentError as e:
        return traj_dir, None, "AlignmentError: " + " ".join(str(e).split()[:3])
    except Exception as e:  # keep going; report at the end
        return traj_dir, None, f"{type(e).__name__}: {str(e)[:80]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alfworld_root", required=True, help="folder containing train/, valid_seen/, ...")
    ap.add_argument("--out", default="data/transitions")
    ap.add_argument("--splits", nargs="+", default=["train", "valid_seen", "valid_unseen"])
    ap.add_argument("--limit", type=int, default=0, help="max trajectories per split (0 = all)")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    for split in args.splits:
        games = sorted(glob.glob(os.path.join(args.alfworld_root, split, "*", "*", "game.tw-pddl")))
        dirs = [os.path.dirname(g) for g in games]
        if args.limit:
            dirs = dirs[: args.limit]
        print(f"[{split}] {len(dirs)} trajectories with ALFWorld games")
        n_ok, n_tr, errors = 0, 0, collections.Counter()
        by_type = collections.Counter()
        # maxtasksperchild: the TextWorld PDDL backend leaks temp disk space (several GB per
        # 50 games); recycling worker processes releases it.
        with open(os.path.join(args.out, f"{split}.jsonl"), "w") as f, \
                Pool(args.workers, maxtasksperchild=25) as pool:
            for i, (d, trs, err) in enumerate(pool.imap_unordered(_work, [(d, split) for d in dirs], chunksize=4)):
                if err:
                    errors[err] += 1
                    continue
                n_ok += 1
                for t in trs:
                    n_tr += 1
                    by_type[t["action"]] += 1
                    f.write(json.dumps(t) + "\n")
                if (i + 1) % 200 == 0:
                    print(f"  {i + 1}/{len(dirs)}  ok={n_ok}")
        report = {
            "split": split, "trajectories": len(dirs), "aligned": n_ok,
            "alignment_rate": n_ok / max(1, len(dirs)), "transitions": n_tr,
            "transitions_by_action": dict(by_type), "failures": dict(errors.most_common()),
        }
        json.dump(report, open(os.path.join(args.out, f"{split}_report.json"), "w"), indent=2)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

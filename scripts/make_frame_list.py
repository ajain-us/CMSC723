#!/usr/bin/env python
"""List only the ALFRED frames the pipeline needs, as 7-Zip include patterns.

The full ALFRED archive is ~109 GB (videos, every frame, features). We need
about 25k frames (~1 GB). 7-Zip can extract just
those with:  7z x full_2.1.0.7z -o<dest> -i@frames.txt

    python scripts/make_frame_list.py data/transitions frames.txt
"""
import gzip
import json
import os
import sys


def main():
    tdir, out = sys.argv[1], sys.argv[2]
    sep = sys.argv[3] if len(sys.argv) > 3 else "\\"
    pats = set()
    for split in ("train", "valid_seen", "valid_unseen"):
        p = os.path.join(tdir, f"{split}.jsonl")
        if not os.path.exists(p) and os.path.exists(p + ".gz"):
            f = gzip.open(p + ".gz", "rt")
        elif os.path.exists(p):
            f = open(p)
        else:
            continue
        for line in f:
            t = json.loads(line)
            task, trial = t["traj"].split("/")
            for fr in (t["frame_t"], t["frame_tp1"]):
                stem = os.path.splitext(fr)[0]
                pats.add(sep.join(["full_2.1.0", split, task, trial, "raw_images", stem + ".*"]))
    with open(out, "w") as f:
        f.write("\n".join(sorted(pats)) + "\n")
    print(f"{len(pats)} frame patterns -> {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Get only the ALFRED frames this project uses, downloading only the parts of
the 116 GB archive that contain them (~38 GB instead of 116 GB).

full_2.1.0.7z is a solid 7z archive split into ~125 compressed blocks. Our
~25k frames live in 19 of them. This script

  1. downloads the archive's index (last ~25 MB) into a *sparse* local file
     of the full archive size (NTFS sparse: unwritten ranges take no disk),
  2. lists it with 7-Zip and finds the blocks that hold the frames in
     frames.txt (from scripts/make_frame_list.py),
  3. downloads just those blocks' byte ranges (parallel, resumable),
  4. extracts the frames with 7-Zip (which only decodes the needed blocks).

    python scripts/fetch_alfred_frames.py data/alfred/frames.txt data/alfred
    (rerun to resume; add --delete_archive to remove the sparse archive at the end)
"""
import argparse
import collections
import concurrent.futures as cf
import json
import os
import struct
import subprocess
import sys
import time
import urllib.request

URL = "https://ai2-vision-alfred.s3-us-west-2.amazonaws.com/full_2.1.0.7z"
BS = "\\"


def get(url, start, end, tries=20):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
        except Exception as e:  # noqa: BLE001
            print(f"  retry {start}-{end}: {e}", flush=True)
        time.sleep(min(60, 2 + 3 * k))
    raise RuntimeError(f"failed to download {start}-{end}")


def read_num(b, i):
    """7z variable-length UINT64."""
    first = b[i]
    i += 1
    mask, val = 0x80, 0
    for k in range(8):
        if first & mask == 0:
            return val | ((first & (mask - 1)) << (8 * k)), i
        val |= b[i] << (8 * k)
        i += 1
        mask >>= 1
    return val, i


def find_7z():
    for p in ("7z", r"C:\Program Files\7-Zip\7z.exe"):
        try:
            subprocess.run([p, "i"], capture_output=True, check=True)
            return p
        except (OSError, subprocess.CalledProcessError):
            pass
    sys.exit("7-Zip not found: winget install 7zip.7zip")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("dest")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--chunk_mb", type=int, default=32)
    ap.add_argument("--delete_archive", action="store_true")
    args = ap.parse_args()
    sz = find_7z()
    os.makedirs(args.dest, exist_ok=True)
    arc = os.path.join(args.dest, "full_2.1.0.sparse.7z")
    state_path = arc + ".done.json"

    # 1. sparse archive with the signature header and the (encoded) index
    head = urllib.request.urlopen(urllib.request.Request(args.url, method="HEAD"), timeout=60)
    total = int(head.headers["Content-Length"])
    sig = get(args.url, 0, 31)
    off, nsize, _ = struct.unpack("<QQI", sig[12:32])
    nh = get(args.url, 32 + off, 32 + off + nsize - 1)
    hdr_start = 32 + off
    if nh[0] == 0x17:  # kEncodedHeader -> kPackInfo packPos numStreams kSize size
        i = 2
        pack_pos, i = read_num(nh, i)
        _, i = read_num(nh, i)
        i += 1
        pack_size, i = read_num(nh, i)
        hdr_start = 32 + pack_pos
    if not os.path.exists(arc):
        with open(arc, "wb") as f:
            f.write(sig)
        if os.name == "nt":
            subprocess.run(["fsutil", "sparse", "setflag", arc], check=True, capture_output=True)
        with open(arc, "r+b") as f:
            f.write(b"")
            f.seek(hdr_start)
            f.write(get(args.url, hdr_start, total - 1))
    print(f"archive {total / 1e9:.1f} GB, index at {hdr_start}")

    # 2. list, map frames -> blocks
    listing = subprocess.run([sz, "l", "-slt", arc], capture_output=True, check=True).stdout.decode(
        "utf-8", "replace")
    stems, packed = {}, {}
    cur = {}
    for line in listing.splitlines() + ["Path = "]:
        if line.startswith("Path = "):
            if cur.get("Block"):  # empty for folders and empty files
                b = int(cur["Block"])
                if cur.get("Packed Size"):
                    packed[b] = int(cur["Packed Size"])
                if BS + "raw_images" + BS in cur["Path"]:
                    stems[os.path.splitext(cur["Path"])[0]] = b
            cur = {"Path": line[7:]}
        elif " = " in line:
            k, v = line.split(" = ", 1)
            cur[k] = v
    nb = len(packed)
    assert sorted(packed) == list(range(nb)), "unexpected block numbering"
    assert 32 + sum(packed.values()) == hdr_start, "pack streams do not tile the archive"
    starts = {}
    pos = 32
    for b in range(nb):
        starts[b] = pos
        pos += packed[b]
    pats = [ln.strip() for ln in open(args.frames, encoding="utf-8") if ln.strip()]
    need = collections.Counter()
    missing = 0
    for p in pats:
        b = stems.get(p[:-2] if p.endswith(".*") else os.path.splitext(p)[0])
        if b is None:
            missing += 1
        else:
            need[b] += 1
    print(f"{len(pats)} frames: {len(pats) - missing} found in {len(need)}/{nb} blocks, {missing} not in archive")
    need_bytes = sum(packed[b] for b in need)
    print(f"downloading {need_bytes / 1e9:.1f} GB of {total / 1e9:.1f} GB")

    # 3. download the needed blocks (resumable)
    done = set(json.load(open(state_path))) if os.path.exists(state_path) else set()
    chunk = args.chunk_mb << 20
    jobs = []
    for b in sorted(need):
        s, e = starts[b], starts[b] + packed[b]
        for a in range(s, e, chunk):
            jobs.append((a, min(e, a + chunk) - 1))
    todo = [j for j in jobs if f"{j[0]}-{j[1]}" not in done]
    print(f"{len(jobs) - len(todo)}/{len(jobs)} chunks already done")
    t0, got = time.time(), 0
    fh = open(arc, "r+b")

    def work(j):
        return j, get(args.url, *j)

    with cf.ThreadPoolExecutor(args.threads) as ex:
        for n, fut in enumerate(cf.as_completed([ex.submit(work, j) for j in todo]), 1):
            (a, z), data = fut.result()
            fh.seek(a)
            fh.write(data)
            done.add(f"{a}-{z}")
            got += len(data)
            if n % 20 == 0 or n == len(todo):
                fh.flush()
                json.dump(sorted(done), open(state_path, "w"))
                el = time.time() - t0
                print(f"  {n}/{len(todo)} chunks, {got / 1e9:.1f} GB, {got / el / 1e6:.0f} MB/s, "
                      f"eta {(len(todo) - n) * el / n / 60:.0f} min", flush=True)
    fh.close()
    json.dump(sorted(done), open(state_path, "w"))

    # 4. extract
    print("extracting ...", flush=True)
    r = subprocess.run([sz, "x", arc, f"-o{args.dest}", f"-i@{args.frames}", "-y", "-bso0", "-bsp1"])
    n = sum(len(fs) for _, _, fs in os.walk(os.path.join(args.dest, "full_2.1.0")))
    print(f"7z exit {r.returncode}; {n} files under {args.dest}/full_2.1.0 (want {len(pats) - missing})")
    if r.returncode != 0 or n < len(pats) - missing:
        sys.exit(1)
    if args.delete_archive:
        os.remove(arc)
        os.remove(state_path)


if __name__ == "__main__":
    main()

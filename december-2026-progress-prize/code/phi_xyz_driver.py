#!/usr/bin/env python3
"""phi_xyz_driver.py -- sweep driver for phi-built surface volumes.

One segment at a time, resumable per stage, sequential (this VM already
runs the P2 and 1667 sweeps). Stages per segment:
  1. fetch   -- tifxyz bundle into phi_xyz/<scroll>/<seg>/ (copy from a
                local source dir, or curl from the public S3 prefix).
  2. build   -- phi_xyz_build.py: bicubic upsample + normals + trilinear
                sampling of the scroll's volume -> seg_<seg>.zarr (31 slices).
  3. infer   -- infer_seg.py (established villa ink_9um, 4 maps).
  4. lucas   -- phi_xyz_tiled_lucas.py (LOCKED/MARGINAL/REJECTED).
  5. renders -- render_locks.py + contact sheet (best effort, non-fatal).
  6. tally   -- per-scroll tally JSON.
Decode (phi_xyz_decode.py) and the phaistos ledger run separately on the
tallied lock JSONs, so they can run on partial tallies too.

Usage: venv/bin/python phi_xyz_driver.py <config.json> [--only SEG]
       [--stop-after N] [--skip-decode]
Config (see phi_xyz/1203/phi_xyz_config.json for the 1203 example):
  scroll, volume_url, volume_name, volume_shape [z,y,x], spacing_um,
  upsample, mm_per_px, cache_dir, work_root, segments [names],
  fetch: {"kind": "local", "src_root": ...} or
         {"kind": "s3", "prefix": "PHercXXXX/segments/raw/"}.
Disk guard: stops cleanly if free space falls under 20 GB.
"""
import json
import os
import shutil
import subprocess
import sys
import time

import zarr
import numpy as np

CFG_PATH = sys.argv[1]
CFG = json.load(open(CFG_PATH))
ONLY = None
STOP_AFTER = None
for a in sys.argv[2:]:
    if a.startswith("--only="):
        ONLY = a.split("=", 1)[1]
    elif a.startswith("--stop-after="):
        STOP_AFTER = int(a.split("=", 1)[1])

DECODE = os.path.dirname(os.path.abspath(__file__))
VENV_PY = os.path.expanduser("~/workspace/vesuvius-phi-ledger/pherc0800/venv/bin/python")
SCROLL = CFG["scroll"]
WORK = CFG["work_root"]
os.makedirs(WORK, exist_ok=True)
LOG_PATH = os.path.join(WORK, "driver.log")
PROGRESS = os.path.join(WORK, "phi_xyz_progress.jsonl")
TALLY_PATH = os.path.join(WORK, "phi_xyz_tally.json")
BUILD_CFG = os.path.join(WORK, "phi_xyz_build_config.json")
# the build config is the scroll config minus the driver-only keys
json.dump({k: CFG[k] for k in ("scroll", "volume_url", "volume_name",
                               "volume_shape", "spacing_um", "upsample",
                               "cache_dir")}, open(BUILD_CFG, "w"), indent=1)

S3_ROOT = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
NEED_FILES = ["x.tif", "y.tif", "z.tif", "meta.json"]


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def run(cmd, log_path):
    with open(log_path, "ab") as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    return r.returncode


def disk_free_gb():
    st = os.statvfs(WORK)
    return st.f_bavail * st.f_frsize / 1e9


def load_tally():
    if os.path.exists(TALLY_PATH):
        return json.load(open(TALLY_PATH))
    return {"scroll": SCROLL, "segments": {}, "totals": {"LOCKED": 0, "MARGINAL": 0, "REJECTED": 0}}


def save_tally(t):
    json.dump(t, open(TALLY_PATH, "w"), indent=1)


def zarr_ok(seg_dir, seg):
    zpath = os.path.join(seg_dir, f"seg_{seg}.zarr")
    try:
        g = zarr.open_group(zpath, mode="r")
        a = g["0"]
        if a.shape[0] != 31:
            return False
        mid = np.asarray(a[15])
        return bool((mid > 0).sum() > 1000)
    except Exception:
        return False


def maps_done(seg_dir, seg):
    out = os.path.join(seg_dir, "out")
    names = [f"ink_pred_{seg}_seed42_forward.tif",
             f"ink_pred_{seg}_seed42_reverse.tif",
             f"ink_pred_{seg}_seed43_forward.tif",
             f"ink_pred_{seg}_seed43_reverse.tif"]
    return all(os.path.exists(os.path.join(out, n)) for n in names)


def fetch_seg(seg):
    seg_dir = os.path.join(WORK, seg)
    os.makedirs(seg_dir, exist_ok=True)
    have = all(os.path.exists(os.path.join(seg_dir, f)) for f in NEED_FILES)
    if have:
        return seg_dir
    f = CFG["fetch"]
    if f["kind"] == "local":
        src = os.path.join(f["src_root"], seg)
        for name in NEED_FILES + ["generations.tif", "overlapping.json"]:
            s = os.path.join(src, name)
            d = os.path.join(seg_dir, name)
            if os.path.exists(s) and not os.path.exists(d):
                shutil.copy2(s, d)
    elif f["kind"] == "s3":
        # prefix + seg + subpath (subpath "" for plain tifxyz bundles;
        # e.g. "mesh/intermediate/tifxyz_original" for mesh segments)
        sub = f.get("subpath", "").strip("/")
        base = f["prefix"].rstrip("/") + "/" + seg + "/"
        if sub:
            base += sub + "/"
        prefix = base
        for name in NEED_FILES + ["generations.tif"]:
            dst = os.path.join(seg_dir, name)
            if os.path.exists(dst):
                continue
            url = S3_ROOT + prefix + name
            r = subprocess.run(["curl", "-s", "-S", "-o", dst, "-w", "%{http_code}",
                                "--retry", "3", "--max-time", "300", url],
                               capture_output=True, text=True)
            if (r.stdout or "").strip() != "200":
                try:
                    os.remove(dst)
                except OSError:
                    pass
                if name in NEED_FILES:
                    log(f"[{seg}] FETCH FAIL {name} code={(r.stdout or '').strip()}")
                    return None
    else:
        raise ValueError(f"unknown fetch kind {f['kind']}")
    if not all(os.path.exists(os.path.join(seg_dir, n)) for n in NEED_FILES):
        log(f"[{seg}] fetch incomplete")
        return None
    return seg_dir


def main():
    tally = load_tally()
    done = set(tally["segments"].keys())
    segs = [s for s in CFG["segments"] if (ONLY is None or s == ONLY)]
    n_done_this_run = 0
    for seg in segs:
        if seg in done:
            log(f"[{seg}] already tallied, skipped")
            continue
        if STOP_AFTER is not None and n_done_this_run >= STOP_AFTER:
            log(f"stop-after={STOP_AFTER} reached")
            break
        if disk_free_gb() < 20.0:
            log(f"DISK GUARD: free={disk_free_gb():.1f} GB < 20 GB -- stopping cleanly")
            break
        seg_dir = fetch_seg(seg)
        if seg_dir is None:
            continue
        # stage 2: build
        if not zarr_ok(seg_dir, seg):
            log(f"[{seg}] build surface volume ...")
            rc = run([VENV_PY, "-u", os.path.join(DECODE, "phi_xyz_build.py"),
                      seg, seg_dir, BUILD_CFG],
                     os.path.join(seg_dir, "build.log"))
            if rc != 0 or not zarr_ok(seg_dir, seg):
                log(f"[{seg}] BUILD FAILED rc={rc} -- moving on, will revisit")
                with open(PROGRESS, "a") as f:
                    f.write(json.dumps({"segment": seg, "stage": "build", "status": "FAILED"}) + "\n")
                continue
        else:
            log(f"[{seg}] zarr exists and verifies, build skipped")
        # stage 3: infer (tiled, phinary — tiles with per-tile checkpoints,
        # memory-aware sizing, superposition gate: a tile starts only when
        # the box holds two inference children, else it waits for room)
        if not maps_done(seg_dir, seg):
            log(f"[{seg}] infer 4 maps (tiled) ...")
            rc = run([VENV_PY, "-u", os.path.join(DECODE, "phi_xyz_tiled_infer.py"),
                      seg, seg_dir], os.path.join(seg_dir, "infer.log"))
            if rc != 0 or not maps_done(seg_dir, seg):
                log(f"[{seg}] INFERENCE FAILED rc={rc} -- moving on, will revisit")
                with open(PROGRESS, "a") as f:
                    f.write(json.dumps({"segment": seg, "stage": "infer", "status": "FAILED"}) + "\n")
                continue
        else:
            log(f"[{seg}] 4 maps exist, infer skipped")
        # stage 4: LUCAS
        lock_json = os.path.join(seg_dir, f"lucas_lock_{seg}.json")
        if not os.path.exists(lock_json):
            log(f"[{seg}] LUCAS ...")
            rc = run([VENV_PY, "-u", os.path.join(DECODE, "phi_xyz_tiled_lucas.py"),
                      seg, seg_dir, str(CFG["mm_per_px"])],
                     os.path.join(seg_dir, "lucas.log"))
            if rc != 0 or not os.path.exists(lock_json):
                log(f"[{seg}] LUCAS FAILED rc={rc} -- moving on, will revisit")
                with open(PROGRESS, "a") as f:
                    f.write(json.dumps({"segment": seg, "stage": "lucas", "status": "FAILED"}) + "\n")
                continue
        else:
            log(f"[{seg}] lock JSON exists, LUCAS skipped")
        # stage 5: renders (best effort, non-fatal)
        outdir = os.path.join(seg_dir, "out")
        renders = [f for f in os.listdir(outdir)
                   if f.startswith("lock_") and f.endswith(".png")] if os.path.isdir(outdir) else []
        if not renders:
            pred = os.path.join(outdir, f"ink_pred_{seg}_seed42_forward.tif")
            rc = run([VENV_PY, "-u", os.path.join(DECODE, "pherc0500p2_segments", "render_locks.py"),
                      lock_json, os.path.join(seg_dir, f"seg_{seg}.zarr"),
                      pred, "--outdir", outdir], os.path.join(seg_dir, "render.log"))
            if rc != 0:
                log(f"[{seg}] render rc={rc} (non-fatal, continuing)")
        # tally
        rep = json.load(open(lock_json))
        t = rep["tally"]
        tally["segments"][seg] = {"volume": CFG["volume_name"], "tally": t,
                                  "hotspots": sum(t.values())}
        for k in ("LOCKED", "MARGINAL", "REJECTED"):
            tally["totals"][k] += t[k]
        save_tally(tally)
        with open(PROGRESS, "a") as f:
            f.write(json.dumps({"segment": seg, "stage": "done", "tally": t}) + "\n")
        n_done_this_run += 1
        log(f"[{seg}] DONE tally={t} running_total={tally['totals']} disk_free={disk_free_gb():.1f} GB")
    log(f"{SCROLL} pass finished. totals={tally['totals']}")


if __name__ == "__main__":
    main()

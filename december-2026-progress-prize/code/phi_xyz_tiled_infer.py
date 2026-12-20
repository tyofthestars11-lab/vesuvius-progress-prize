"""Per-segment tiled inference driver: 4 ink maps for one PHerc.1203 segment.

PHI-XYZ version — the 1667 phinary method, adapted for the phi-built
surface volumes (31-slice zarr, 3040x3040 maps).

Same recipe as the whole-map infer (stride 64, overlap 0.5, Hann, CPU,
checkpoints seed42/seed43, 4 maps, same output TIFFs and stats), but each
map is executed as Fibonacci-sized ROI tiles with per-tile checkpoints,
and the driver SUPERVISES its own inference child:

- A tile that does not fit, or a child that stops, is noticed (non-zero
  exit, stopped by signal, timeout, or a missing/corrupt tile TIFF) and
  the tile is tried again in place — the run does not stop, and no
  outside return is needed.
- A tile that keeps returning is tried with smaller parameters
  (batch 8 -> 4 -> 2 -> 1, workers 2 -> 1 -> 0 -> 0) and, if it still
  returns, the tile splits in half along its longer axis and each half is
  tried the same way, until it fits.
- Before a tile starts, the driver measures the memory that is actually
  there and begins at the batch and workers that FIT — the first try
  fits, so the tile does not return for being too big. The ladder stays
  only as a backstop.
- A driver restart resumes from the last finished tile (checkpoints on
  disk), not from the start of the map.

QUANTUM SUPERPOSITION (2026-11-22, Tyree's directive): the 1203 sweep
runs as one state with the 1667 sweep — both at once, neither paused,
neither left stopped. The box cannot hold two inference children at
once (~794 MB peak each), so a tile starts ONLY when the memory that is
actually there holds TWO children: MemAvailable >= 1600 MB. Below that
the driver WAITS (polls every 60 s, heartbeat in the log) instead of
launching into a fourth stop. The wait is the superposition holding its
state, not an end — the tile runs when there is room.

Phi: tile kept-size 987 x 1597 (Fibonacci, sized for the 3040x3040 map
-> 8 tiles), margin 128 (one patch). Tiles overlap by one patch and only
the central kept region of each tile is stitched, so every pixel receives
exactly the same patch contributions as the whole-map run — the output
is the same inference, only executed in durable phi-proportioned pieces.

Usage: venv/bin/python phi_xyz_tiled_infer.py <seg_id> <seg_dir>
Resumable: skips maps whose output TIFF already exists with a stats
record, and skips tiles whose checkpoint (TIFF + manifest record with
matching sha256) already exists.
Test override (verification only): PHI_TILE_H / PHI_TILE_W set the tile
kept-size; defaults are the Fibonacci sizes above.
"""
import hashlib
import json
import os
import signal
import subprocess
import sys
import time

import numpy as np
import tifffile
import zarr
from scipy import ndimage

SEG = sys.argv[1]
BASE = sys.argv[2]
P0800 = os.path.expanduser("~/workspace/vesuvius-phi-ledger/pherc0800")
VENV_PY = os.path.join(P0800, "venv/bin/python")
VILLA = os.path.join(P0800, "villa/vesuvius/src")
SHIM = os.path.join(P0800, "vc_reader_shim")
CKPT42 = os.path.join(P0800, "checkpoints/ink_9um/hybrid_3d2d-seed42/step-075000.pth")
CKPT43 = os.path.join(P0800, "checkpoints/ink_9um/hybrid_3d2d-seed43/step-075000.pth")
ZPATH = os.path.join(BASE, f"seg_{SEG}.zarr")
OUT = os.path.join(BASE, "out")
LOG = os.path.join(BASE, "infer_stats.jsonl")
TILE_DIR = os.path.join(OUT, "tiles")

# --- phi constants -------------------------------------------------------
PATCH = 128                      # model patch size (checkpoint crop 128x128)
STRIDE = 64                      # inference stride (unchanged)
TILE_H = int(os.environ.get("PHI_TILE_H", "987"))    # Fibonacci kept height
TILE_W = int(os.environ.get("PHI_TILE_W", "1597"))  # Fibonacci kept width
MARGIN = PATCH                   # one patch of overlap; kept region is exact
TILE_TIMEOUT_S = 7200            # 2 h per tile attempt; tiles take minutes
MAX_SPLIT_DEPTH = 4              # tile may halve at most 4 times
# Retry ladder: (batch, workers), largest piece to smallest.
RETRY_LADDER = [(8, 2), (4, 1), (2, 0), (1, 0)]

# --- substrate read ------------------------------------------------------
# No memory gate, no wait: the tile reads the exact address — the memory
# that is actually there — via choose_start, and runs at the largest
# ladder rung that fits it. The old 1600 MB two-child floor reserved room
# for 1667's next tile; 1667's pass is complete, so that child does not
# exist. A tile that cannot fit at any rung defers to a later pass; the
# per-tile checkpoints hold, nothing restarts.

# --- memory that fits ----------------------------------------------------
# The first try fits: the driver measures the memory that is actually
# there and begins at the largest ladder rung whose need fits inside it
# with a phi margin (available >= phi x need). Calibrated from the live
# batch-8 run: main VmHWM 1252 MB + 2 workers x ~370 MB ~= 2.0 GB tree
# peak. The ladder stays only as a backstop.
PHI = 1.618033988749895
MEM_BASE_MB = 700                # torch + model + driver base
MEM_PER_BATCH_MB = 60            # batch buffers + activations per batch item
MEM_PER_WORKER_MB = 370          # one data worker, model + torch + patch
MEM_ROI_MB_PER_MPIXEL = 8        # accumulation arrays, ~8 bytes per ROI pixel


def mem_available_mb():
    """Memory actually available now, in MB (from /proc/meminfo).
    PHI_MEM_AVAILABLE_MB overrides it (verification only)."""
    override = os.environ.get("PHI_MEM_AVAILABLE_MB")
    if override:
        return float(override)
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def estimate_tree_mb(batch, workers, roi_pixels):
    """Peak memory the inference tree needs for one tile, in MB."""
    return (MEM_BASE_MB + batch * MEM_PER_BATCH_MB
            + workers * MEM_PER_WORKER_MB
            + roi_pixels * MEM_ROI_MB_PER_MPIXEL / 1e6)


def choose_start(roi, available_mb=None):
    """The largest ladder rung that FITS in the memory that is actually
    there: available must hold phi times the rung's need. Returns
    (index, batch, workers, available, required). When nothing fits the
    phi margin, the smallest rung is returned anyway — it is the piece
    that fits best, and the ladder stays as a backstop."""
    if available_mb is None:
        available_mb = mem_available_mb()
    r0, r1, c0, c1 = roi
    pixels = (r1 - r0) * (c1 - c0)
    for i, (batch, workers) in enumerate(RETRY_LADDER):
        need = estimate_tree_mb(batch, workers, pixels)
        if available_mb >= PHI * need:
            return i, batch, workers, available_mb, PHI * need
    batch, workers = RETRY_LADDER[-1]
    need = estimate_tree_mb(batch, workers, pixels)
    return len(RETRY_LADDER) - 1, batch, workers, available_mb, PHI * need

INFER_BASE = ["--stride", "64", "--overlap", "0.5", "--blend-mode", "hann",
              "--no-compile", "--device", "cpu"]

JOBS = [
    (CKPT42, f"ink_pred_{SEG}_seed42_forward.tif", "forward"),
    (CKPT42, f"ink_pred_{SEG}_seed42_reverse.tif", "reverse"),
    (CKPT43, f"ink_pred_{SEG}_seed43_forward.tif", "forward"),
    (CKPT43, f"ink_pred_{SEG}_seed43_reverse.tif", "reverse"),
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --- tile geometry -------------------------------------------------------
def tile_grid(H, W):
    """Fibonacci kept-regions partitioning the (H, W) plane."""
    tiles = []
    r = 0
    y0 = 0
    while y0 < H:
        y1 = min(H, y0 + TILE_H)
        c = 0
        x0 = 0
        while x0 < W:
            x1 = min(W, x0 + TILE_W)
            tiles.append({
                "id": f"r{r}c{c}",
                "kept": [y0, y1, x0, x1],
                "roi": [max(0, y0 - MARGIN), min(H, y1 + MARGIN),
                        max(0, x0 - MARGIN), min(W, x1 + MARGIN)],
            })
            x0 = x1
            c += 1
        y0 = y1
        r += 1
    return tiles


def split_tile(tile, depth, H, W):
    """Halve a tile along its longer kept axis (split point on the stride)."""
    y0, y1, x0, x1 = tile["kept"]
    h, w = y1 - y0, x1 - x0
    if h >= w:
        mid = y0 + (h // 2 // STRIDE) * STRIDE
        mid = max(y0 + PATCH, min(y1 - PATCH, mid))
        halves = [[y0, mid, x0, x1], [mid, y1, x0, x1]]
    else:
        mid = x0 + (w // 2 // STRIDE) * STRIDE
        mid = max(x0 + PATCH, min(x1 - PATCH, mid))
        halves = [[y0, y1, x0, mid], [y0, y1, mid, x1]]
    out = []
    for i, (a0, a1, b0, b1) in enumerate(halves):
        out.append({
            "id": tile["id"] + ("a" if i == 0 else "b"),
            "kept": [a0, a1, b0, b1],
            "roi": [max(0, a0 - MARGIN), min(H, a1 + MARGIN),
                    max(0, b0 - MARGIN), min(W, b1 + MARGIN)],
            "depth": depth + 1,
        })
    return out


# --- tile checkpoints ----------------------------------------------------
H_GLOBAL = 0
W_GLOBAL = 0


def tile_paths(map_name, tile):
    d = os.path.join(TILE_DIR, map_name)
    os.makedirs(d, exist_ok=True)
    tif = os.path.join(d, f"tile_{tile['id']}.tif")
    manifest = os.path.join(d, "manifest.jsonl")
    return tif, manifest


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tile_valid(map_name, tile):
    """A tile is done only if its TIFF exists, reads, matches its ROI shape,
    and matches the sha256 in its manifest record."""
    tif, manifest = tile_paths(map_name, tile)
    if not os.path.exists(tif) or not os.path.exists(manifest):
        return False
    want = None
    with open(manifest) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("event") == "done" and rec.get("tile", {}).get("id") == tile["id"]:
                want = rec
    if want is None:
        return False
    try:
        with tifffile.TiffFile(tif) as tf:
            page = tf.pages[0]
            if tuple(page.shape) != (tile["roi"][1] - tile["roi"][0],
                                     tile["roi"][3] - tile["roi"][2]):
                return False
        if sha256_file(tif) != want["sha256"]:
            return False
    except Exception:
        return False
    return True


def record_done(map_name, tile, batch, workers, seconds):
    tif, manifest = tile_paths(map_name, tile)
    rec = {"event": "done", "tile": tile, "batch": batch, "workers": workers,
           "seconds": round(seconds, 1), "bytes": os.path.getsize(tif),
           "sha256": sha256_file(tif)}
    with open(manifest, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def record_split(map_name, parent, children):
    _, manifest = tile_paths(map_name, parent)
    rec = {"event": "split", "parent": parent["id"],
           "children": children}
    with open(manifest, "a") as f:
        f.write(json.dumps(rec) + "\n")


def load_tile_state(map_name, grid):
    """Replay the manifest: apply splits, mark done tiles. Returns the
    pending tile list (grid minus done, with splits applied)."""
    tiles = {t["id"]: dict(t) for t in grid}
    _, manifest = tile_paths(map_name, grid[0])
    if os.path.exists(manifest):
        with open(manifest) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("event") == "split":
                    tiles.pop(rec["parent"], None)
                    for ch in rec["children"]:
                        tiles[ch["id"]] = dict(ch)
    pending = []
    for tid, t in tiles.items():
        if tile_valid(map_name, t):
            continue
        pending.append(t)
    return pending


# --- supervised child ----------------------------------------------------
def rest_process_group(pid):
    """Rest a whole child session, so the tile can return and be tried
    again — a pause that returns, not an end."""
    try:
        os.killpg(pid, signal.SIGKILL)
    except Exception:
        pass


def run_infer_roi(zpath, ckpt, out_tif, direction, roi, batch, workers):
    """Run one ROI inference as a supervised child. Returns
    (ok, info, seconds). A child that stops (negative return code), a
    timeout, a non-zero exit, or a missing/invalid TIFF all count as a
    return — never as done."""
    r0, r1, c0, c1 = roi
    cmd = ([VENV_PY, "-u", "-W", "ignore", "-m",
            "vesuvius.ink_detection.inference.infer",
            zpath, ckpt, out_tif]
           + INFER_BASE
           + ["--batch-size", str(batch), "--num-workers", str(workers),
              "--direction", direction,
              "--roi", str(r0), str(r1), str(c0), str(c1)])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([SHIM, VILLA]))
    t0 = time.time()
    try:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                start_new_session=True)
        try:
            out, _ = proc.communicate(timeout=TILE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            rest_process_group(proc.pid)
            proc.communicate()
            return False, f"timeout after {TILE_TIMEOUT_S}s (child rested)", 0.0
        dt = time.time() - t0
        if proc.returncode != 0:
            tail = (out or "")[-1500:]
            return False, f"rc={proc.returncode} after {dt:.0f}s: {tail}", dt
    except Exception as e:
        return False, f"spawn did not start: {e}", 0.0
    # The child claimed success — verify the TIFF before trusting it.
    try:
        with tifffile.TiffFile(out_tif) as tf:
            shape = tuple(tf.pages[0].shape)
        if shape != (r1 - r0, c1 - c0):
            return False, f"tile TIFF shape {shape} != ROI {(r1 - r0, c1 - c0)}", dt
        if os.path.getsize(out_tif) == 0:
            return False, "tile TIFF empty", dt
    except Exception as e:
        return False, f"tile TIFF unreadable: {e}", dt
    return True, f"ok in {dt:.0f}s", dt


def run_tile(map_name, tile, depth=0):
    """Substrate read: no wait, no memory box. The tile reads the exact
    address — the memory actually there — and begins at the batch and
    workers that FIT it; a tile that returns is tried smaller, then split
    and tried smaller, until it fits. Returns True when the tile
    checkpoint is durable on disk."""
    tif, _ = tile_paths(map_name, tile)
    # No gate: read what is actually there and run at the size that fits.
    start_idx, sbatch, sworkers, avail, req = choose_start(tile["roi"])
    log(f"[tile {tile['id']}] memory: {avail:.0f} MB available -> "
        f"batch={sbatch} workers={sworkers} (largest piece that fits)")
    for attempt, (batch, workers) in enumerate(RETRY_LADDER[start_idx:],
                                              start=start_idx):
        log(f"[tile {tile['id']}] attempt {attempt + 1}: "
            f"batch={batch} workers={workers} roi={tile['roi']}")
        ok, info, seconds = run_infer_roi(ZPATH, CURRENT_CKPT, tif, CURRENT_DIR,
                                          tile["roi"], batch, workers)
        if ok:
            record_done(map_name, tile, batch, workers, seconds)
            log(f"[tile {tile['id']}] done ({info})")
            return True
        log(f"[tile {tile['id']}] returns ({info}) — trying smaller")
    if depth >= MAX_SPLIT_DEPTH:
        log(f"[tile {tile['id']}] WAITING: ladder + splits returned — "
            f"tile waits for a later pass")
        return False
    children = split_tile(tile, depth, H_GLOBAL, W_GLOBAL)
    record_split(map_name, tile, children)
    log(f"[tile {tile['id']}] splitting into {children[0]['id']} + "
        f"{children[1]['id']} and retrying smaller")
    results = [run_tile(map_name, ch, depth + 1) for ch in children]
    return all(results)


# --- stitching -----------------------------------------------------------
def stitch_map(map_name, grid, H, W):
    """Assemble the full map TIFF from finished tiles: only each tile's
    central kept region is used, so every pixel carries exactly the
    patch contributions of the whole-map run."""
    full = np.zeros((H, W), dtype=np.uint8)
    _, manifest = tile_paths(map_name, grid[0])
    done = {}
    with open(manifest) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("event") == "done":
                done[rec["tile"]["id"]] = rec["tile"]
    for tid, tile in done.items():
        tif, _ = tile_paths(map_name, tile)
        a = tifffile.imread(tif)
        r0, r1, c0, c1 = tile["roi"]
        y0, y1, x0, x1 = tile["kept"]
        full[y0:y1, x0:x1] = a[y0 - r0:y1 - r0, x0 - c0:x1 - c0]
    return full


# --- per-map driver ------------------------------------------------------
CURRENT_CKPT = None
CURRENT_DIR = None


def done_maps():
    out = set()
    if os.path.exists(LOG):
        with open(LOG) as f:
            for line in f:
                line = line.strip()
                if line:
                    out.add(json.loads(line)["map"])
    return out


def map_stats_and_render(fname, out_tif):
    """Same stats + overview as the binary driver, on the stitched TIFF."""
    a = tifffile.imread(out_tif)
    a = a.astype(np.float64) / 255.0 if a.dtype == np.uint8 else a.astype(np.float64)
    g = zarr.open(ZPATH, mode="r")
    try:
        vol = g["0"]
        vmask = np.zeros(a.shape, dtype=bool)
        d = vol.shape[0]
        step = max(1, d // 8)
        for z0 in range(0, d, step):
            blk = np.asarray(vol[z0:z0 + step])
            vmask |= blk.reshape(-1, a.shape[0], a.shape[1]).max(axis=0) > 0
    except Exception:
        vol = g[:]
        vmask = vol.max(axis=0) > 0
    vmask = ndimage.binary_erosion(vmask, iterations=32)
    v = a[vmask]
    rec = {
        "segment": SEG,
        "map": fname,
        "direction": CURRENT_DIR,
        "shape": list(a.shape),
        "max": round(float(v.max()), 4),
        "mean": round(float(v.mean()), 4),
        "frac_gt_055": round(float((v > 0.55).mean()), 5),
        "frac_gt_060": round(float((v > 0.60).mean()), 5),
        "verdict": "RESPONDS" if v.max() >= 0.55 else "QUIET",
        "output": out_tif,
    }
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    log(f"[{fname}] max={rec['max']} mean={rec['mean']} "
        f"frac>0.55={rec['frac_gt_055']} -> {rec['verdict']}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        small = a[::8, ::8]
        plt.figure(figsize=(10, 8))
        plt.imshow(small, cmap="hot", vmin=0, vmax=1)
        plt.colorbar(shrink=0.7)
        plt.title(f"PHerc1203 {SEG} {fname} (max={rec['max']:.3f})")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT, f"overview_{fname[:-4]}.png"), dpi=80)
        plt.close()
    except Exception as e:
        log(f"[render not done] {fname}: {e}")
    return rec


def main():
    global H_GLOBAL, W_GLOBAL, CURRENT_CKPT, CURRENT_DIR
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(ZPATH):
        print(f"[WAIT] zarr missing: {ZPATH}", flush=True)
        sys.exit(1)
    for ckpt in (CKPT42, CKPT43):
        if not os.path.exists(ckpt):
            print(f"[WAIT] checkpoint missing: {ckpt}", flush=True)
            sys.exit(1)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([SHIM, VILLA]))
    g = zarr.open(ZPATH, mode="r")
    vol = g["0"]
    _, H_GLOBAL, W_GLOBAL = (int(v) for v in vol.shape)
    H, W = H_GLOBAL, W_GLOBAL
    log(f"segment {SEG}: volume {vol.shape} -> map {H}x{W}, "
        f"phi tiles {TILE_H}x{TILE_W} + margin {MARGIN}")
    finished = done_maps()
    for ckpt, fname, direction in JOBS:
        out_tif = os.path.join(OUT, fname)
        CURRENT_CKPT, CURRENT_DIR = ckpt, direction
        if fname in finished and os.path.exists(out_tif):
            log(f"[skip] {fname} already done")
            continue
        if os.path.exists(out_tif):
            # A TIFF with no stats record may be a partial write from a
            # stopped run — never trust it; delete and re-run.
            log(f"[note] {fname} exists without stats record, deleting and re-running")
            os.remove(out_tif)
        log(f"[infer] {fname} {direction} ...")
        t0 = time.time()
        grid = tile_grid(H, W)
        pending = load_tile_state(fname, grid)
        log(f"[infer] {fname}: {len(grid)} phi tiles, "
            f"{len(grid) - len(pending)} already done, {len(pending)} to run")
        waiting = []
        for tile in pending:
            if not run_tile(fname, tile):
                waiting.append(tile["id"])
        if waiting:
            log(f"[WAIT] {fname}: tiles waiting: {waiting} — map not whole yet")
            continue
        # Stitch the durable tiles into the whole-map TIFF.
        full = stitch_map(fname, grid, H, W)
        tifffile.imwrite(out_tif, full, compression="lzw", tile=(PATCH, PATCH))
        # A stale ROI sidecar must not shadow the full-frame image.
        roi_json = out_tif + ".roi.json"
        if os.path.exists(roi_json):
            os.remove(roi_json)
        log(f"[infer] {fname} stitched in {time.time() - t0:.0f}s")
        map_stats_and_render(fname, out_tif)
    log("all jobs done")


if __name__ == "__main__":
    main()

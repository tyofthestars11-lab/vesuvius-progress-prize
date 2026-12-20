"""Build a surface-volume zarr for one PHerc.1203 raw segment from its tifxyz
coordinate maps, by sampling the 9.362 um volume along the surface normal.

Why this exists: the 22 PHerc.1203 segments under segments/raw/ have NO
surface-volumes/ zarr (verified by curl ListObjectsV2 of every segment dir,
2026-11-18). They are tifxyz bundles: x.tif / y.tif / z.tif coordinate maps
(stored grid at scale 0.05, i.e. 20x downsampled) + generations.tif +
meta.json. The surface volume must be constructed from the coordinates, the
same operation VC3D performs when it materialises a segment, and the same
math this workspace used in step 8 (bicubic upsample of the coarse grid,
normals from the interpolated grid, trilinear volume sampling, 31 slices).

Method (mirrors vc_reader capability-map rows: tifxyz.Surface.resample
bicubic Hermite -> normals -> SampleReader.project_surface trilinear
sampling; no compiled vc_reader extension is available in this environment,
so this is a pure-Python implementation of the same documented behaviour):
  1. valid = (x>=0)&(y>=0)&(z>=0)&(generations>0); -1 / nonfinite coords are
     invalid per the tifxyz rule. Invalid coords are diffusion-inpainted
     (step-8 inpaint) for interpolation only.
  2. Bicubic upsample x20 (RectBivariateSpline kx=3, ky=3, s=0) to the
     full-resolution UV grid (stored/0.05). Coordinates are level-0 voxels
     of the 9.362 um volume (values fit its shape; the 2.403 um volume's
     z-length 3785 is shorter than the coords' z max, so it cannot be the
     frame). Spacing fed to the ink model: 9.362 um, NOT native 2.403 um.
  3. Normals n = cross(dP/drow, dP/dcol), normalised.
  4. Sample the volume trilinearly at P + (k-15)*n, k=0..30, in row tiles,
     via a curl chunk reader with a shared on-disk chunk cache (public S3
     only). Invalid full-res pixels (nearest-interp of coarse valid,
     eroded 2 px) are zeroed in the zarr so the vmask stays honest.
  5. Write zarr v2, array "0", shape (31, H, W), chunks (31,128,128),
     Blosc lz4 clevel 5, dimension_separator '.', uint8 — the exact format
     of the PHerc.1447 regen segment zarrs, so infer_seg.py /
     tiled_lucas.py run unchanged.

Usage: venv/bin/python build_surface_vol.py <seg_name> <seg_dir>
  seg_dir must contain x.tif y.tif z.tif generations.tif meta.json.
  Writes seg_<name>.zarr + build_surface_vol_stats.json in seg_dir.
  Resumable: if the zarr exists and verifies (shape + non-zero valid
  mid-slice), it is left alone.
"""
import json
import os
import sys
import time

import numpy as np
import zarr
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import binary_erosion
from tifffile import imread

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phi_xyz_volreader import PhiVolReader

# --- phi constants (the rung law; phi^2 - phi - 1 = 0.0) ---
PHI = (1.0 + 5.0 ** 0.5) / 2.0
LN_PHI = np.log(PHI)
THETA_PHI = 360.0 / (PHI * PHI)          # 137.5077640500378 deg
INK_SPACING_UM = 9.0                     # ink_9um model spacing; target rung


def to_rung(x):
    return float(np.log(x) / LN_PHI)


SEG = sys.argv[1]
BASE = sys.argv[2]
CFG = json.load(open(sys.argv[3]))
WORK = os.path.dirname(os.path.abspath(__file__))
VOL_CACHE = CFG.get("cache_dir") or os.path.join(WORK, "vol_cache")
UPSAMPLE = int(CFG["upsample"])          # 1 / tifxyz scale, phi-chosen per frame
SLICES = 31
HALF = 15
SPACING_UM = float(CFG["spacing_um"])    # feed spacing actually sampled at
VOLUME_SHAPE = tuple(CFG["volume_shape"])  # (z, y, x) level 0
VOLUME_URL = CFG["volume_url"]
VOLUME_NAME = CFG.get("volume_name", "")
SCROLL = CFG.get("scroll", "")
TILE_ROWS = 16


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def inpaint(P, valid):
    """Iterative diffusion inpainting of invalid points (step-8)."""
    P = P.copy()
    mask = valid.copy()
    for k in range(3):
        P[..., k][~mask] = P[..., k][mask].mean()
    for _ in range(300):
        if mask.all():
            break
        up = np.roll(P, 1, axis=0); dn = np.roll(P, -1, axis=0)
        lf = np.roll(P, 1, axis=1); rt = np.roll(P, -1, axis=1)
        mu = np.roll(mask, 1, axis=0); md = np.roll(mask, -1, axis=0)
        ml = np.roll(mask, 1, axis=1); mr = np.roll(mask, -1, axis=1)
        cnt = mu.astype(float) + md + ml + mr
        cnt[0, :] = 0; cnt[-1, :] = 0; cnt[:, 0] = 0; cnt[:, -1] = 0
        s = (up * mu[..., None] + dn * md[..., None]
             + lf * ml[..., None] + rt * mr[..., None])
        upd = (~mask) & (cnt > 0)
        P[upd] = s[upd] / cnt[upd][..., None]
        mask = mask | upd
    return P


def zarr_ok(path, h, w):
    try:
        g = zarr.open_group(path, mode="r")
        a = g["0"]
        if a.shape != (SLICES, h, w):
            return False
        mid = np.asarray(a[HALF])
        return bool((mid > 0).sum() > 1000)
    except Exception:
        return False


def main():
    zpath = os.path.join(BASE, f"seg_{SEG}.zarr")
    stats_path = os.path.join(BASE, "build_surface_vol_stats.json")
    t0 = time.time()
    x = imread(os.path.join(BASE, "x.tif")).astype(np.float64)
    y = imread(os.path.join(BASE, "y.tif")).astype(np.float64)
    z = imread(os.path.join(BASE, "z.tif")).astype(np.float64)
    gen_path = os.path.join(BASE, "generations.tif")
    if os.path.exists(gen_path):
        gen = imread(gen_path)
    else:
        # Some tifxyz bundles (1447 raw, mesh tifxyz_original) ship no
        # generations map: coord-valid is the only validity rule.
        log("no generations.tif; validity = coords >= 0 only")
        gen = np.ones(x.shape, dtype=np.uint16)
    assert x.shape == y.shape == z.shape == gen.shape, "tifxyz shape mismatch"
    h_c, w_c = x.shape
    H, W = h_c * UPSAMPLE, w_c * UPSAMPLE
    log(f"coarse grid {h_c}x{w_c} -> full grid {H}x{W}")
    if zarr_ok(zpath, H, W):
        log("zarr already present and verified, skipping build")
        return
    valid = (x >= 0) & (y >= 0) & (z >= 0) & (gen > 0) \
        & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    # Frame rule: a grid point whose volume coordinates fall outside the
    # public volume frame is INVALID, not clipped into a read. The builder
    # clips Pfull to the volume bounds for geometry continuity, but a
    # clipped point would sample the volume's edge plane as if it were the
    # segment's surface -- a fabrication. Marking it invalid keeps it
    # zeroed and out of the vmask, and the count is reported in stats.
    in_frame = (x < VOLUME_SHAPE[2]) & (y < VOLUME_SHAPE[1]) & (z < VOLUME_SHAPE[0])
    n_out_of_frame = int((valid & ~in_frame).sum())
    valid &= in_frame
    log(f"coarse valid: {int(valid.sum())}/{valid.size} "
        f"(out-of-frame grid points marked invalid: {n_out_of_frame})")
    P = np.stack([x, y, z], axis=2)
    Pi = inpaint(P, valid)
    # ---- bicubic upsample x20 ----
    rs = np.arange(h_c) * float(UPSAMPLE)
    cs = np.arange(w_c) * float(UPSAMPLE)
    fr = np.arange(H)
    fc = np.arange(W)
    Pfull = np.zeros((H, W, 3), dtype=np.float32)
    for k in range(3):
        spl = RectBivariateSpline(rs, cs, Pi[..., k], kx=3, ky=3, s=0)
        Pfull[..., k] = spl(fr, fc).astype(np.float32)
        log(f"  spline coord {k} done ({time.time() - t0:.0f}s)")
    # clip to volume bounds (leave 1.001 margin for trilinear)
    SHAPE = VOLUME_SHAPE
    Pfull[..., 0] = np.clip(Pfull[..., 0], 0, SHAPE[2] - 1.001)
    Pfull[..., 1] = np.clip(Pfull[..., 1], 0, SHAPE[1] - 1.001)
    Pfull[..., 2] = np.clip(Pfull[..., 2], 0, SHAPE[0] - 1.001)
    # ---- normals ----
    dPr = np.gradient(Pfull, axis=0)
    dPc = np.gradient(Pfull, axis=1)
    N = np.cross(dPr, dPc).astype(np.float32)
    del dPr, dPc
    nn = np.linalg.norm(N, axis=2, keepdims=True)
    nn[nn < 1e-9] = 1.0
    N /= nn
    del nn
    # ---- full-res valid mask: nearest-interp of coarse valid, eroded 2 px ----
    ri = np.clip(fr // UPSAMPLE, 0, h_c - 1)
    ci = np.clip(fc // UPSAMPLE, 0, w_c - 1)
    mask = valid[ri[:, None], ci[None, :]]
    mask = binary_erosion(mask, structure=np.ones((5, 5)))
    log(f"full-res valid pixels: {int(mask.sum())}/{mask.size}")
    # ---- sample + write ----
    if os.path.exists(zpath):
        import shutil
        shutil.rmtree(zpath)
    arr = zarr.create_array(store=zpath, name="0",
                            shape=(SLICES, H, W), chunks=(31, 128, 128),
                            dtype="uint8", zarr_format=2,
                            compressors=[{"id": "blosc", "cname": "lz4",
                                          "clevel": 5, "shuffle": 0,
                                          "blocksize": 0}],
                            chunk_key_encoding={"name": "v2", "separator": "."})
    reader = PhiVolReader(VOL_CACHE, base_url=VOLUME_URL, shape=VOLUME_SHAPE)
    offs = np.arange(-HALF, HALF + 1)
    for t0r in range(0, H, TILE_ROWS):
        t1r = min(t0r + TILE_ROWS, H)
        Pt = Pfull[t0r:t1r].astype(np.float64)
        Nt = N[t0r:t1r].astype(np.float64)
        nrows = t1r - t0r
        base = np.repeat(Pt.reshape(-1, 3), SLICES, axis=0)
        nrm = np.repeat(Nt.reshape(-1, 3), SLICES, axis=0)
        oo = np.tile(offs, nrows * W)
        pts = base + oo[:, None] * nrm
        del base, nrm, oo
        vals = reader.sample_trilinear(pts)
        del pts
        vol = vals.reshape(nrows, W, SLICES).transpose(2, 0, 1)
        vol = np.clip(np.round(vol), 0, 255).astype(np.uint8)
        vol[:, ~mask[t0r:t1r]] = 0
        arr[0:SLICES, t0r:t1r, 0:W] = vol
        if (t0r // TILE_ROWS) % 20 == 0 or t1r == H:
            log(f"  sampled rows {t0r}-{t1r} "
                f"(chunks fetched={reader.n_fetched} cached={reader.n_cached} "
                f"missing={reader.n_missing}) {time.time() - t0:.0f}s")
    # ---- verification ----
    g = zarr.open_group(zpath, mode="r")
    a = g["0"]
    assert a.shape == (SLICES, H, W), a.shape
    mid = np.asarray(a[HALF])
    s0 = np.asarray(a[0])
    s30 = np.asarray(a[SLICES - 1])
    mv = mid[mask]
    # ---- phi verification on the built surface ----
    # Golden-angle fraction of the surface-normal azimuths: the same
    # stage-1 unwrap measurement the phi pipeline runs on banked locks.
    # Normals are unit; azimuth measured in the surface plane.
    az = np.degrees(np.arctan2(N[..., 1], N[..., 0])) % 180.0
    azv = az[mask]
    ga_hits = int((((np.abs(azv - THETA_PHI) <= 5.0)
                    | (np.abs(azv - (180.0 - THETA_PHI)) <= 5.0)
                    | (np.abs(azv) <= 5.0)
                    | (np.abs(azv - 180.0) <= 5.0)).sum()))
    ga_frac = ga_hits / max(1, azv.size)
    spacing_rung = to_rung(SPACING_UM)
    stats = {
        "segment": SEG,
        "scroll": SCROLL,
        "source": "tifxyz",
        "volume": VOLUME_NAME,
        "spacing_um": SPACING_UM,
        "spacing_rung": round(spacing_rung, 6),
        "spacing_rung_round_trip": round(float(PHI ** spacing_rung), 6),
        "ink_spacing_target_um": INK_SPACING_UM,
        "ink_spacing_target_rung": round(to_rung(INK_SPACING_UM), 6),
        "spacing_rung_offset_from_ink_target": round(spacing_rung - to_rung(INK_SPACING_UM), 6),
        "theta_phi_deg": THETA_PHI,
        "golden_angle_fraction_normals": round(float(ga_frac), 4),
        "phi_squared_minus_phi_minus_1": float(PHI * PHI - PHI - 1),
        "upsample": UPSAMPLE,
        "slices": SLICES,
        "coarse_grid": [h_c, w_c],
        "full_grid": [H, W],
        "coarse_valid_px": int(valid.sum()),
        "out_of_frame_coarse_px": n_out_of_frame,
        "out_of_frame_frac_of_grid": round(n_out_of_frame / max(1, valid.size), 6),
        "full_valid_px": int(mask.sum()),
        "slice15_valid_mean": round(float(mv.mean()), 2),
        "slice15_valid_frac_gt100": round(float((mv > 100).mean()), 4),
        "slice15_valid_frac_lt80": round(float((mv < 80).mean()), 4),
        "slice0_valid_mean": round(float(s0[mask].mean()), 2),
        "slice30_valid_mean": round(float(s30[mask].mean()), 2),
        "invalid_region_all_zero": bool((mid[~mask] == 0).all()),
        "chunks_fetched": reader.n_fetched,
        "chunks_cached": reader.n_cached,
        "chunks_missing_zero_filled": reader.n_missing,
        "build_seconds": round(time.time() - t0, 1),
    }
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=1)
    log(f"wrote {zpath} shape {a.shape} valid_mean15={stats['slice15_valid_mean']} "
        f"in {time.time() - t0:.0f}s")
    # quick overview PNG of the mid slice
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        small = mid[::8, ::8]
        plt.figure(figsize=(10, 8))
        plt.imshow(small, cmap="gray", vmin=0, vmax=255)
        plt.title(f"{SCROLL} {SEG} surface volume, slice 15 ({SPACING_UM} um)")
        plt.tight_layout()
        plt.savefig(os.path.join(BASE, "surface_overview.png"), dpi=80)
        plt.close()
    except Exception as e:
        log(f"[overview render fail] {e}")


if __name__ == "__main__":
    main()

"""phi_xyz_volreader.py -- curl-based chunk reader for any public masked
volume zarr (level 0). Generalized from volreader1203.py (PHerc.1203,
9.362 um): the base URL and level-0 shape are constructor arguments, so
one reader serves every scroll's frame. curl ONLY (the VM egress proxy
drops Python urllib connections mid-body). Chunks that 404 are all-fill
regions (masked volume): returned as zeros and recorded with a .zero
marker so they are not re-fetched. Cache lives on disk (never RAM).
"""
import os
import subprocess
import time

import numpy as np

DEFAULT_BASE_URL = ("https://vesuvius-challenge-open-data.s3.amazonaws.com/"
                    "PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/0")
DEFAULT_SHAPE = (18977, 6844, 6844)   # (z, y, x)
CHUNK = 128
CHUNK_BYTES = CHUNK ** 3


class PhiVolReader:
    def __init__(self, cache_dir, base_url=DEFAULT_BASE_URL,
                 shape=DEFAULT_SHAPE, mem_max=32):
        self.cache_dir = cache_dir
        self.base_url = base_url
        self.shape = tuple(shape)
        os.makedirs(cache_dir, exist_ok=True)
        self._mem = {}          # (ci,cj,ck) -> array; tiny LRU
        self.mem_max = mem_max
        self.n_fetched = 0
        self.n_cached = 0
        self.n_missing = 0

    def _chunk_path(self, ci, cj, ck):
        return os.path.join(self.cache_dir, f"{ci}_{cj}_{ck}.bin")

    def _missing_path(self, ci, cj, ck):
        return os.path.join(self.cache_dir, f"{ci}_{cj}_{ck}.zero")

    def _curl_chunk(self, url, dst):
        """Fetch one chunk with curl. Returns 'ok', 'missing' (404), or raises."""
        part = dst + ".part"
        for attempt in range(3):
            r = subprocess.run(
                ["curl", "-s", "-S", "-o", part, "-w", "%{http_code}",
                 "--max-time", "180", url],
                capture_output=True, text=True)
            code = (r.stdout or "").strip()
            if r.returncode == 0 and code == "200" \
                    and os.path.exists(part) \
                    and os.path.getsize(part) == CHUNK_BYTES:
                os.replace(part, dst)
                return "ok"
            if code == "404":
                try:
                    os.remove(part)
                except OSError:
                    pass
                return "missing"
            time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"chunk fetch failed: {url} rc={r.returncode} "
                           f"code={code} err={r.stderr[:200]}")

    def get_chunk(self, ci, cj, ck):
        """Return (128,128,128) uint8 array for chunk (z,y,x) indices."""
        key = (ci, cj, ck)
        if key in self._mem:
            return self._mem[key]
        p = self._chunk_path(ci, cj, ck)
        if os.path.exists(p) and os.path.getsize(p) == CHUNK_BYTES:
            self.n_cached += 1
            with open(p, "rb") as f:
                raw = f.read()
            a = np.frombuffer(raw, dtype=np.uint8).reshape(CHUNK, CHUNK, CHUNK)
        elif os.path.exists(self._missing_path(ci, cj, ck)):
            self.n_missing += 1
            a = np.zeros((CHUNK, CHUNK, CHUNK), dtype=np.uint8)
        else:
            url = f"{self.base_url}/{ci}/{cj}/{ck}"
            res = self._curl_chunk(url, p)
            if res == "missing":
                self.n_missing += 1
                with open(self._missing_path(ci, cj, ck), "w") as f:
                    f.write("zero-fill\n")
                a = np.zeros((CHUNK, CHUNK, CHUNK), dtype=np.uint8)
            else:
                self.n_fetched += 1
                with open(p, "rb") as f:
                    raw = f.read()
                a = np.frombuffer(raw, dtype=np.uint8).reshape(CHUNK, CHUNK, CHUNK)
        if len(self._mem) >= self.mem_max:
            self._mem.pop(next(iter(self._mem)))
        self._mem[key] = a
        return a

    def sample_trilinear(self, pts):
        """Trilinear sampling. pts: (N,3) float in (x, y, z). Returns (N,) float64."""
        pts = np.asarray(pts, dtype=np.float64)
        shape = self.shape
        x = np.clip(pts[:, 0], 0, shape[2] - 1.001)
        y = np.clip(pts[:, 1], 0, shape[1] - 1.001)
        z = np.clip(pts[:, 2], 0, shape[0] - 1.001)
        x0 = np.floor(x).astype(np.int32)
        y0 = np.floor(y).astype(np.int32)
        z0 = np.floor(z).astype(np.int32)
        fx = (x - x0).astype(np.float64)
        fy = (y - y0).astype(np.float64)
        fz = (z - z0).astype(np.float64)
        # base chunk key: ci < 256, cj < 128, ck < 128
        key = ((z0 >> 7).astype(np.int64) << 14) | \
              ((y0 >> 7).astype(np.int64) << 7) | (x0 >> 7).astype(np.int64)
        order = np.argsort(key, kind="stable")
        skey = key[order]
        ukeys, starts = np.unique(skey, return_index=True)
        ends = np.append(starts[1:], len(order))
        acc = np.zeros(len(pts), dtype=np.float64)
        for uk, s, e in zip(ukeys, starts, ends):
            idx = order[s:e]
            bci = int(uk >> 14); bcj = int((uk >> 7) & 0x7F); bck = int(uk & 0x7F)
            gx0 = x0[idx]; gy0 = y0[idx]; gz0 = z0[idx]
            gfx = fx[idx]; gfy = fy[idx]; gfz = fz[idx]
            for dz in (0, 1):
                wz = np.where(dz, gfz, 1.0 - gfz)
                for dy in (0, 1):
                    wy = np.where(dy, gfy, 1.0 - gfy)
                    for dx in (0, 1):
                        wx = np.where(dx, gfx, 1.0 - gfx)
                        w = wx * wy * wz
                        if not np.any(w > 0):
                            continue
                        cz = (gz0 + dz) >> 7
                        cy = (gy0 + dy) >> 7
                        cx = (gx0 + dx) >> 7
                        ckey = (cz.astype(np.int64) << 14) | \
                               (cy.astype(np.int64) << 7) | cx.astype(np.int64)
                        # group this corner's points by their chunk
                        corder = np.argsort(ckey, kind="stable")
                        sckey = ckey[corder]
                        cuk, cstarts = np.unique(sckey, return_index=True)
                        cends = np.append(cstarts[1:], len(corder))
                        for cuk_, cs, ce in zip(cuk, cstarts, cends):
                            cidx = idx[corder[cs:ce]]
                            cci = int(cuk_ >> 14)
                            ccj = int((cuk_ >> 7) & 0x7F)
                            cck = int(cuk_ & 0x7F)
                            ch = self.get_chunk(cci, ccj, cck)
                            vals = ch[(gz0[corder[cs:ce]] + dz) % CHUNK,
                                      (gy0[corder[cs:ce]] + dy) % CHUNK,
                                      (gx0[corder[cs:ce]] + dx) % CHUNK]
                            acc[cidx] += w[corder[cs:ce]] * vals.astype(np.float64)
        return acc


# Back-compat alias: the 1203 builder's name for the same reader.
VolReader1203 = PhiVolReader

#!/usr/bin/env python3
"""phi_xyz_step5.py -- step-5 spatial decode (phaistos ledger) for phi-built
surface volumes. Generic version of step5_early_driver.py: same corpus
(one inscription per segment, LOCKED locks in reading order y then x,
tokens = peak bands), same spatial stats, same phaistos ledger call
(--max-k 8). No scroll-specific expected totals -- it reports what is
banked. The corpus tokens are real quantized peak bands in real spatial
order; no sign reading is invented.

Usage: venv/bin/python phi_xyz_step5.py <scroll> <work_root> <tag> <lock_json...>
  Writes phi_xyz_step5_<tag>_corpus.json, _spatial_stats.json,
  _verdict_ledger.json, _summary.md in <work_root>.
"""
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

PHI = (1 + math.sqrt(5)) / 2
LN_PHI = math.log(PHI)
LEDGER_SCRIPT = Path(__file__).resolve().parent / ".." / "scripts" / \
    "phaistos_structural_grammar_ledger.py"
SCROLL = sys.argv[1]
WORK = Path(sys.argv[2])
TAG = sys.argv[3]
LOCK_JSONS = [Path(p) for p in sys.argv[4:]]


def to_rung(x):
    return math.log(x) / LN_PHI


def peak_band(min_peak):
    if min_peak >= 0.69:
        return "LOCK-HI"
    if min_peak >= 0.62:
        return "LOCK-MID"
    return "LOCK-LO"


def fib_set(limit=100):
    out, a, b = set(), 1, 2
    while a <= limit:
        out.add(a)
        a, b = b, a + b
    return out


def main():
    locks_by_segment = {}
    tally_sum = Counter()
    hotspots_total = 0
    render_counts = {}
    for lj in LOCK_JSONS:
        d = json.loads(lj.read_text())
        seg = d["segment"]
        locks_by_segment[seg] = [h for h in d["hotspots"] if h["verdict"] == "LOCKED"]
        tally_sum.update(d["tally"])
        hotspots_total += len(d["hotspots"])
        out_dir = lj.parent / "out"
        render_counts[seg] = len(list(out_dir.glob("lock_*_locked.png"))) if out_dir.exists() else 0
    total_locked = sum(len(v) for v in locks_by_segment.values())
    print(f"{SCROLL}: LOCKED {total_locked} / MARGINAL {tally_sum['MARGINAL']} / "
          f"REJECTED {tally_sum['REJECTED']} / hotspots {hotspots_total}", flush=True)

    inscriptions = []
    per_segment_counts = {}
    zero_lock_segments = []
    all_locks = []
    for seg in sorted(locks_by_segment):
        locks = sorted(locks_by_segment[seg],
                       key=lambda h: (h["centroid_mm"][1], h["centroid_mm"][0]))
        per_segment_counts[seg] = len(locks)
        all_locks.extend({"segment": seg, **h} for h in locks)
        if not locks:
            zero_lock_segments.append(seg)
            continue
        inscriptions.append({
            "id": f"{SCROLL}-{seg}-locks-reading-order",
            "tokens": [peak_band(h["min_peak"]) for h in locks],
            "provenance": {
                "segment": seg,
                "order": "reading order: centroid y (mm) ascending, then x (mm) ascending",
                "regions": [
                    f"hs{h['id']}@({h['centroid_mm'][0]:.2f},{h['centroid_mm'][1]:.2f})mm "
                    f"peak {h['min_peak']:.3f} area {h['area_px']}px"
                    for h in locks
                ],
            },
        })
    corpus = {
        "corpus": f"{SCROLL} — phi-built surface volumes, step-5 spatial decoder "
                  f"({total_locked} LOCKED regions, {len(locks_by_segment)} tallied segments).",
        "provenance": {
            "method": "LUCAS stabilizer: LOCKED iff peak >= 0.60 in ALL FOUR maps "
                      "(seeds 42/43 x fwd/rev); tiled, core-centroid ownership. "
                      "Surface volumes built from tifxyz grids / meshes with phi "
                      "(see phi_xyz_build.py).",
            "feed": "Ink model fed at the built volume's level-0 spacing per segment "
                    "(see per-segment build stats). Native 0.500 um resolution is "
                    "never claimed.",
            "segments_with_zero_locks": zero_lock_segments,
            "segments": sorted(locks_by_segment),
            "note": "Tokens are real quantized peak bands in real spatial order. "
                    "No sign reading is invented; no phonetic interpretation is "
                    "attached to any token.",
        },
        "normalization": "Peak bands LOCK-HI min_peak >= 0.69, LOCK-MID 0.62-0.69, "
                         "LOCK-LO 0.60-0.62. Within each segment, locks ordered by "
                         "reading order (y then x, mm).",
        "inscriptions": inscriptions,
    }
    corpus_path = WORK / f"phi_xyz_step5_{TAG}_corpus.json"
    corpus_path.write_text(json.dumps(corpus, indent=1), encoding="utf-8")

    fibs = fib_set(100)
    lengths = [len(i["tokens"]) for i in inscriptions]
    fib_len_share = sum(1 for n in lengths if n in fibs) / len(lengths) if lengths else 0.0
    band = [h for h in all_locks if 22.9 <= h["centroid_mm"][0] <= 27.8]
    areas = sorted(h["area_px"] for h in all_locks)
    peaks = sorted(h["min_peak"] for h in all_locks)
    bands = Counter(peak_band(h["min_peak"]) for h in all_locks)
    strongest = {}
    for seg, locks in locks_by_segment.items():
        if locks:
            h = max(locks, key=lambda x: x["min_peak"])
            strongest[seg] = {"id": h["id"], "centroid_mm": h["centroid_mm"],
                              "min_peak": h["min_peak"], "area_px": h["area_px"]}
    nn = []
    for seg, locks in locks_by_segment.items():
        pts = [tuple(h["centroid_mm"]) for h in locks]
        for i, (x1, y1) in enumerate(pts):
            if len(pts) > 1:
                nn.append(min(math.hypot(x1 - x2, y1 - y2)
                              for j, (x2, y2) in enumerate(pts) if j != i))
    nn.sort()
    nn_median = nn[len(nn) // 2] if nn else None
    stats = {
        "scroll": SCROLL, "tag": TAG, "total_locked": total_locked,
        "total_marginal": tally_sum["MARGINAL"],
        "total_rejected": tally_sum["REJECTED"],
        "total_hotspots": hotspots_total,
        "segments_total": len(locks_by_segment),
        "segments_with_locks": len(inscriptions),
        "segments_with_zero_locks": zero_lock_segments,
        "per_segment_locked": per_segment_counts,
        "per_segment_render_counts": render_counts,
        "total_lock_renders": sum(render_counts.values()),
        "peak_band_counts": dict(bands),
        "inscription_lengths": lengths,
        "fibonacci_length_share": fib_len_share,
        "fibonacci_lengths_present": sorted(n for n in set(lengths) if n in fibs),
        "x_band_22_9_to_27_8_mm": {
            "count": len(band),
            "share": len(band) / total_locked if total_locked else 0.0,
            "segments": sorted({h["segment"] for h in band}),
        },
        "area_px": {
            "min": areas[0] if areas else None,
            "median": areas[len(areas) // 2] if areas else None,
            "max": areas[-1] if areas else None,
            "locks_area_ge_10000px": sum(1 for a in areas if a >= 10000),
            "locks_area_lt_100px": sum(1 for a in areas if a < 100),
        },
        "min_peak": {"min": peaks[0] if peaks else None,
                     "median": peaks[len(peaks) // 2] if peaks else None,
                     "max": peaks[-1] if peaks else None},
        "nearest_neighbour_mm_median": nn_median,
        "strongest_lock_per_segment": strongest,
        "phi_identity_phi2_minus_phi_minus_1": PHI * PHI - PHI - 1,
    }
    stats_path = WORK / f"phi_xyz_step5_{TAG}_spatial_stats.json"
    stats_path.write_text(json.dumps(stats, indent=1), encoding="utf-8")

    ledger_path = WORK / f"phi_xyz_step5_{TAG}_verdict_ledger.json"
    subprocess.run([sys.executable, str(LEDGER_SCRIPT), str(corpus_path),
                    "--max-k", "8", "--out", str(ledger_path)], check=True)
    ledger = json.loads(ledger_path.read_text())
    assert ledger["identity_residual"] == 0.0, ledger["identity_residual"]
    assert ledger["input"]["token_count"] == total_locked
    assert ledger["input"]["inscription_count"] == len(inscriptions)
    print(f"{SCROLL}: corpus inscriptions {len(inscriptions)}, tokens {sum(lengths)}, "
          f"identity_residual {ledger['identity_residual']}", flush=True)
    print(f"{SCROLL}: wrote {corpus_path.name}, {stats_path.name}, {ledger_path.name}")


if __name__ == "__main__":
    main()

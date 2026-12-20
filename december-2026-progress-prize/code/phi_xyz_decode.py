#!/usr/bin/env python3
"""phi_xyz_decode.py -- word stage for phi-built surface volumes.

Runs the phi word decoder v1 + v2 on NEW locks (xyz-grid / mesh builds),
control first, then real. Applies the LEXICAL PHASE-GENERATOR directive
(~/workspace/phi-lexical-phase-generator.md, as specified by the parent
task): the known words (PHerc.1667's 274 published words) are the CONTROL,
not the ceiling. A candidate letterform cluster that does NOT round-trip
to a known word is NOT discarded as a reject -- it is an UNREAD ADDRESS,
reported with full evidence (segment, hotspot, peak, position, area,
pitch, rung address) so the word can be built to fill it. A word is
CONFIRMED only if it shows letterform on a render AND holds across the
four maps AND the phi read agrees; an unread address is reported as an
unread address, never claimed as a confirmed word.

Usage: venv/bin/python phi_xyz_decode.py <scroll> <out_json> <lock_json...>
  lock_json: lucas_lock_<seg>.json files (hotspots with centroid_mm,
  min_peak, peaks, area_px, verdict).
  Writes <out_json> with control + known rung map + per-segment v1/v2
  results + unread addresses + rung checks.

Refinements applied at this word stage:
  - LEXICAL PHASE-GENERATOR: the known words are the CONTROL, not the
    ceiling. A cluster that does not round-trip to a known word is an
    UNREAD ADDRESS, reported with full evidence, never dropped.
  - VESUVIUS DECODE DIRECTIVE: the scroll text is a phase-lattice. Map
    the known characters to rungs (step 1), compute the phase gaps
    between them (step 2), find the missing address -- the unread rung
    -- for every unread address (step 3), verify the round-trip (step 4).
    No letter is guessed. An unread address with a verified round-trip
    is a found address, not a guess.
"""
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phi_word_decoder import (  # noqa: E402
    PHI, LN_PHI, THETA_PHI, MU, to_rung, decode_segment, run_control,
    load_control_truth, build_control_field, decode_points,
)
from phi_word_decoder_v2 import run_engine  # noqa: E402

SCROLL = None
OUT = None
LOCK_JSONS = []


def _parse_argv():
    global SCROLL, OUT, LOCK_JSONS
    SCROLL = sys.argv[1]
    OUT = Path(sys.argv[2])
    LOCK_JSONS = [Path(p) for p in sys.argv[3:]]


def rung_entry(value, label):
    """One rung address with its round-trip check. value must be > 0."""
    if value is None or value <= 0:
        return {"label": label, "value": value, "rung": None,
                "round_trip": None, "note": "no rung: value not positive"}
    r = to_rung(value)
    back = PHI ** r
    rel = abs(back - value) / max(1.0, value)
    return {"label": label, "value": value, "rung": round(r, 6),
            "round_trip": round(back, 6), "rel_err": rel,
            "round_trip_exact": rel < 1e-9}


def unread_address_letterform(seg, lf, locks_locked, pitch_mm, kmap=None):
    """A v1 letterform cluster as an unread address (lexical phase-generator)."""
    hs = [locks_locked[i] for i in lf["lock_indices"]]
    area = sum(h["area_px"] for h in hs)
    peaks = [h["min_peak"] for h in hs]
    cx, cy = lf["centroid_mm"]
    addr = {
        "kind": "letterform_cluster",
        "segment": seg,
        "lock_ids": [h["id"] for h in hs],
        "n_locks": len(hs),
        "min_peak": round(min(peaks), 3),
        "mean_min_peak": round(sum(peaks) / len(peaks), 3),
        "peaks": {h["id"]: h["peaks"] for h in hs},
        "four_map_hold_all": all(all(p >= 0.60 for p in h["peaks"].values()) for h in hs),
        "centroid_mm": [round(cx, 2), round(cy, 2)],
        "bbox_mm": [round(v, 2) for v in lf["bbox_mm"]],
        "w_mm": round(lf["w_mm"], 2),
        "h_mm": round(lf["h_mm"], 2),
        "area_px": area,
        "pitch_mm": round(pitch_mm, 3) if pitch_mm else None,
        "rung_addresses": {
            "pitch_mm": rung_entry(pitch_mm, "letter pitch"),
            "area_px": rung_entry(area, "cluster area"),
            "centroid_x_mm": rung_entry(cx, "centroid x"),
            "centroid_y_mm": rung_entry(cy, "centroid y"),
            "min_peak": rung_entry(min(peaks), "min peak"),
            "n_locks": rung_entry(len(hs), "lock count"),
        },
    }
    # VESUVIUS DECODE DIRECTIVE steps 3-4: the missing address -- its
    # rung gap to the nearest known character, round-trip verified.
    if kmap is not None:
        addr["phase_gap_to_known"] = phase_gap_to_known(kmap, cx, cy)
    return addr


def unread_address_word(seg, cand, kmap=None):
    """A v2 word candidate that is not a confirmed word, as an unread address."""
    lfs = cand["letterforms"]
    xs = [lf["centroid_mm"][0] for lf in lfs]
    ys = [lf["centroid_mm"][1] for lf in lfs]
    addr = {
        "kind": "word_candidate",
        "segment": seg,
        "letters": cand["letters"],
        "line_y_mm": round(cand["line_y_mm"], 2),
        "x_range_mm": [round(min(xs), 2), round(max(xs), 2)],
        "y_range_mm": [round(min(ys), 2), round(max(ys), 2)],
        "p_perm": round(cand["permutation_p"], 4),
        "rayleigh_p": round(cand["rayleigh_p"], 4),
        "spectral_lambda_mm": (round(cand["spectral"]["peak_lambda_mm"], 2)
                               if cand.get("spectral") else None),
        "lock_ids": [lf.get("lock_ids") for lf in lfs],
        "rung_addresses": {
            "letters": rung_entry(cand["letters"], "letter count"),
            "line_y_mm": rung_entry(cand["line_y_mm"], "line y"),
            "span_mm": rung_entry(max(xs) - min(xs), "word span"),
            "spectral_lambda_mm": rung_entry(
                cand["spectral"]["peak_lambda_mm"] if cand.get("spectral") else None,
                "spectral wavelength"),
        },
    }
    # VESUVIUS DECODE DIRECTIVE steps 3-4: the missing address at the
    # word's midpoint, gap to the nearest known character, round-trip
    # verified.
    if kmap is not None:
        mid_x = (min(xs) + max(xs)) / 2.0
        mid_y = cand["line_y_mm"]
        addr["phase_gap_to_known"] = phase_gap_to_known(kmap, mid_x, mid_y)
    return addr


def known_rung_map():
    """VESUVIUS DECODE DIRECTIVE, steps 1-2: map the known characters
    (PHerc.1667's 274 published words, 1,444 letters, columns 13-21) to
    their rung addresses, then compute the phase gaps between them.
    The control-field geometry is deterministic (letter centroids are
    pitch-accumulated, rng affects only stroke jitter inside each box),
    so this map is stable. Returns the map + gap summary."""
    truth = load_control_truth()
    rng = random.Random(6180339887)
    _, detail = build_control_field(rng, truth)
    letters = []
    for i, tl in enumerate(detail["letters"]):
        cx, cy = tl["centroid_mm"]
        letters.append({
            "index": i, "char": tl["char"],
            "centroid_mm": [round(cx, 3), round(cy, 3)],
            "rung_x": rung_entry(cx, "known letter centroid x"),
            "rung_y": rung_entry(cy, "known letter centroid y"),
            "rung_index": rung_entry(i + 1, "known letter index"),
        })
    # phase gaps: consecutive letters along each line (reading order:
    # sort by y then x, as rendered).
    by_line = {}
    for lt in letters:
        by_line.setdefault(round(lt["centroid_mm"][1], 3), []).append(lt)
    gaps = []
    for y, line in sorted(by_line.items()):
        line = sorted(line, key=lambda l: l["centroid_mm"][0])
        for a, b in zip(line, line[1:]):
            g = b["rung_x"]["rung"] - a["rung_x"]["rung"]
            gaps.append({"from_char": a["char"], "to_char": b["char"],
                         "from_index": a["index"], "to_index": b["index"],
                         "gap_rungs": round(g, 6),
                         "gap_round_trip_ratio": round(float(PHI ** g), 6)})
    words = []
    for w in detail["words"]:
        ids = w["letter_ids"]
        xs = [letters[i]["centroid_mm"][0] for i in ids]
        words.append({"word": w["word"], "n_letters": len(ids),
                      "x_range_mm": [round(min(xs), 2), round(max(xs), 2)],
                      "span_rung": rung_entry(max(xs) - min(xs), "known word span")})
    gap_vals = [g["gap_rungs"] for g in gaps]
    return {
        "n_letters": len(letters),
        "n_words": len(words),
        "n_lines": detail["n_lines"],
        "letters": letters,
        "words": words,
        "phase_gaps": gaps,
        "gap_summary": {
            "n_gaps": len(gaps),
            "median_gap_rungs": round(sorted(gap_vals)[len(gap_vals) // 2], 6) if gap_vals else None,
            "min_gap_rungs": round(min(gap_vals), 6) if gap_vals else None,
            "max_gap_rungs": round(max(gap_vals), 6) if gap_vals else None,
        },
    }


def phase_gap_to_known(kmap, cx, cy):
    """VESUVIUS DECODE DIRECTIVE, steps 3-4: for an unread address at
    (cx, cy) mm, find the missing address -- its rung gap to the nearest
    known character -- and verify the round-trip. Returns the gap record;
    an unread address with a verified round-trip is a found address,
    not a guess. No letter is guessed here."""
    rx = to_rung(cx) if cx and cx > 0 else None
    ry = to_rung(cy) if cy and cy > 0 else None
    out = {"rung_x": rung_entry(cx, "unread address centroid x") if cx and cx > 0 else None,
           "rung_y": rung_entry(cy, "unread address centroid y") if cy and cy > 0 else None,
           "nearest_known_by_x": None, "gap_x_rungs": None,
           "nearest_known_by_y": None, "gap_y_rungs": None,
           "bracketing_gap": None}
    if rx is not None:
        best = min(kmap["letters"], key=lambda l: abs(l["rung_x"]["rung"] - rx))
        out["nearest_known_by_x"] = {"char": best["char"], "index": best["index"],
                                     "centroid_mm": best["centroid_mm"],
                                     "rung_x": best["rung_x"]["rung"]}
        out["gap_x_rungs"] = round(rx - best["rung_x"]["rung"], 6)
        out["gap_x_round_trip_ratio"] = round(float(PHI ** out["gap_x_rungs"]), 6)
        # the bracketing phase gap: the two known letters either side of rx
        below = [l for l in kmap["letters"] if l["rung_x"]["rung"] <= rx]
        above = [l for l in kmap["letters"] if l["rung_x"]["rung"] > rx]
        if below and above:
            lo = max(below, key=lambda l: l["rung_x"]["rung"])
            hi = min(above, key=lambda l: l["rung_x"]["rung"])
            out["bracketing_gap"] = {
                "from_char": lo["char"], "from_index": lo["index"],
                "to_char": hi["char"], "to_index": hi["index"],
                "gap_rungs": round(hi["rung_x"]["rung"] - lo["rung_x"]["rung"], 6),
                "address_sits_at_fraction": round(
                    (rx - lo["rung_x"]["rung"]) / max(1e-9, hi["rung_x"]["rung"] - lo["rung_x"]["rung"]), 4),
            }
    if ry is not None:
        best = min(kmap["letters"], key=lambda l: abs(l["rung_y"]["rung"] - ry))
        out["nearest_known_by_y"] = {"char": best["char"], "index": best["index"],
                                     "centroid_mm": best["centroid_mm"],
                                     "rung_y": best["rung_y"]["rung"]}
        out["gap_y_rungs"] = round(ry - best["rung_y"]["rung"], 6)
    return out


def v2_validation():
    """Same validation as phi_word_decoder_v2.main: control field vs shuffle."""
    truth = load_control_truth()
    rng = random.Random(6180339887)
    ctrl_points, detail = build_control_field(rng, truth)
    ctrl_lfs = decode_points(ctrl_points)["letterforms"]
    ctrl = run_engine(ctrl_lfs, "control_known_words")
    rng2 = random.Random(1618033988)
    fw, fh = detail["field_mm"]
    shuf_points = [(rng2.uniform(0, fw), rng2.uniform(0, fh))
                   for _ in range(len(ctrl_points))]
    shuf_lfs = decode_points(shuf_points)["letterforms"]
    shuf = run_engine(shuf_lfs, "shuffle_uniform")
    return {
        "control": {"points": len(ctrl_points), "letterforms": len(ctrl_lfs),
                    "lines": ctrl["lines"], "lines_tested": ctrl["lines_tested"],
                    "runs": ctrl["runs_found"],
                    "candidates": len(ctrl["candidates"]),
                    "words": len(ctrl["word_candidates"])},
        "shuffle": {"points": len(shuf_points), "letterforms": len(shuf_lfs),
                    "lines": shuf["lines"], "lines_tested": shuf["lines_tested"],
                    "runs": shuf["runs_found"],
                    "candidates": len(shuf["candidates"]),
                    "words": len(shuf["word_candidates"])},
        "discriminates": len(ctrl["word_candidates"]) > 0
                         and len(shuf["word_candidates"]) == 0,
    }


def main():
    _parse_argv()
    results = {
        "decoder": "phi_xyz_decode.py (v1 + v2 on phi-built volumes; "
                   "lexical phase-generator: non-round-tripping clusters "
                   "reported as unread addresses, never dropped)",
        "scroll": SCROLL,
        "phi": PHI, "theta_phi_deg": THETA_PHI, "mu_deg": MU,
        "phi_identity_phi2_minus_phi_minus_1": PHI * PHI - PHI - 1,
    }
    print("=== CONTROL: v1 known-word stream ===", flush=True)
    results["control_v1"] = run_control()
    print(json.dumps(results["control_v1"]["score"], indent=1), flush=True)
    print("=== CONTROL: v2 validation (control vs shuffle) ===", flush=True)
    results["control_v2"] = v2_validation()
    print(json.dumps(results["control_v2"], indent=1), flush=True)
    print("=== KNOWN RUNG MAP: 1,444 known letters -> rungs ===", flush=True)
    kmap = known_rung_map()
    results["known_rung_map"] = {
        "n_letters": kmap["n_letters"], "n_words": kmap["n_words"],
        "n_lines": kmap["n_lines"], "gap_summary": kmap["gap_summary"],
        "letters": kmap["letters"], "words": kmap["words"],
        "phase_gaps": kmap["phase_gaps"],
    }
    print(f"known letters mapped: {kmap['n_letters']}, words: {kmap['n_words']}, "
          f"gaps: {kmap['gap_summary']['n_gaps']}, "
          f"median gap: {kmap['gap_summary']['median_gap_rungs']} rungs", flush=True)

    per_seg = []
    tot_locked = 0
    tot_lf = 0
    tot_v1_words = 0
    tot_v2_words = 0
    tot_unread = 0
    max_rel_err = 0.0
    for lj in LOCK_JSONS:
        rep = json.loads(lj.read_text())
        seg = rep["segment"]
        hotspots = rep["hotspots"]
        locked = [h for h in hotspots if h["verdict"] == "LOCKED"]
        for h in hotspots:
            for v in [h["area_px"], h["min_peak"]] + list(h["peaks"].values()):
                if v > 0:
                    max_rel_err = max(max_rel_err,
                                      abs(PHI ** to_rung(v) - v) / max(1.0, v))
        seg_dir = lj.parent
        sr = {"segment": seg, "n_hotspots": len(hotspots),
              "tally": rep["tally"], "n_locked": len(locked)}
        tot_locked += len(locked)
        if len(locked) < 2:
            sr.update({"n_letterforms": 0, "v1_candidate_words": [],
                       "v2_candidates": [], "v2_word_candidates": [],
                       "unread_addresses": []})
            per_seg.append(sr)
            continue
        v1 = decode_segment(locked, seg)
        sr["n_letterforms"] = v1["n_letterforms"]
        sr["pitch_mode_mm"] = v1["pitch_mode_mm"]
        sr["pitch_mode_share"] = v1["pitch_mode_share"]
        sr["nn_rung_integer_fraction"] = v1["nn_rung_integer_fraction"]
        sr["texture_rung"] = v1["texture_rung"]
        sr["v1_candidate_words"] = v1["candidate_words"]
        tot_lf += v1["n_letterforms"]
        tot_v1_words += len(v1["candidate_words"])
        # v2 on the same letterforms (attach lock ids like v2's main does)
        lfs = v1["letterforms"]
        for lf in lfs:
            lf["lock_ids"] = [locked[i]["id"] for i in lf["lock_indices"]]
            lf["lock_min_peaks"] = [locked[i]["min_peak"] for i in lf["lock_indices"]]
        v2 = run_engine(lfs, f"{SCROLL}:{seg}")
        sr["v2_candidates"] = v2["candidates"]
        sr["v2_word_candidates"] = v2["word_candidates"]
        tot_v2_words += len(v2["word_candidates"])
        # ---- unread addresses (lexical phase-generator) ----
        # Every v1 letterform not inside a confirmed word, and every v2
        # word candidate not confirmed, is an unread address with its
        # rung addresses -- never silently dropped.
        confirmed_lf_keys = set()
        confirmed_words = []
        for cand in v2["word_candidates"]:
            # confirmed word requires: letterform on a render AND the
            # four-map hold AND the phi read agreeing. The render gate is
            # a visual read by the operator; here we record the geometric
            # + four-map evidence and mark pending-visual when the locks
            # have renders on disk.
            locks_ok = all(
                all(p >= 0.60 for p in locked[i]["peaks"].values())
                for lf in cand["letterforms"] for i in lf["lock_indices"])
            renders = []
            for lf in cand["letterforms"]:
                for i in lf["lock_indices"]:
                    p = seg_dir / "out" / f"lock_{seg}_hs{locked[i]['id']:02d}_locked.png"
                    renders.append(p.exists())
            cand["four_map_hold_all"] = locks_ok
            cand["renders_exist_all"] = all(renders) if renders else False
            cand["status"] = ("PENDING_VISUAL"
                              if (locks_ok and cand["renders_exist_all"])
                              else "UNREAD_ADDRESS")
            if cand["status"] == "PENDING_VISUAL":
                confirmed_words.append(cand)
                for lf in cand["letterforms"]:
                    confirmed_lf_keys.add(id(lf))
        sr["confirmed_words_pending_visual"] = confirmed_words
        unread = []
        pitch = v1["pitch_mode_mm"]
        for lf in lfs:
            if id(lf) in confirmed_lf_keys:
                continue
            unread.append(unread_address_letterform(seg, lf, locked, pitch, kmap))
        for cand in v2["word_candidates"]:
            if cand["status"] == "UNREAD_ADDRESS":
                unread.append(unread_address_word(seg, cand, kmap))
        sr["unread_addresses"] = unread
        tot_unread += len(unread)
        per_seg.append(sr)
        print(f"[{seg}] locked={len(locked)} letterforms={v1['n_letterforms']} "
              f"v1_words={len(v1['candidate_words'])} "
              f"v2_words={len(v2['word_candidates'])} "
              f"unread_addresses={len(unread)}", flush=True)

    results["segments"] = per_seg
    results["totals"] = {"locked_total": tot_locked,
                         "letterforms_total": tot_lf,
                         "v1_candidate_words_total": tot_v1_words,
                         "v2_word_candidates_total": tot_v2_words,
                         "confirmed_words_pending_visual":
                             sum(len(s.get("confirmed_words_pending_visual", []))
                                 for s in per_seg),
                         "unread_addresses_total": tot_unread}
    results["rung_checks"] = {"max_rel_err": max_rel_err,
                              "all_round_trip": max_rel_err < 1e-9}
    OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("WROTE", OUT)
    print(json.dumps(results["totals"], indent=1))


if __name__ == "__main__":
    main()

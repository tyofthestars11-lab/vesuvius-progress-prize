# December 2026 Vesuvius Progress Prize entry — prepared package

**Entrant:** Tyree Jones (tyofthestarz)  
**Prepared:** 2026-12-20  
**Official deadline:** December 31, 2026, 11:59 PM Pacific  
**Status:** Prepared locally. Not yet published to GitHub and not yet submitted through the official form.

## Proposed title

**Phi-XYZ: golden-ratio surface-volume construction and resumable Fibonacci-tiled ink inference for tifxyz-only Herculaneum segments**

## One-sentence contribution

Phi-XYZ turns tifxyz-only Herculaneum segments that lack public surface volumes into standard 31-slice Zarr surface volumes, runs four-map ink inference in resumable Fibonacci-sized tiles under a memory gate, and records every resulting hotspot through an exact golden-ratio rung ledger without guessing letters.

## Why this is December progress

The December work completed the PHerc.1667 sweep across 19 tallied segments and carried the same phi-governed pipeline into PHerc.1203, where five of 22 segments are tallied and the sixth segment has a verified built surface volume with inference in progress. The contribution is the reusable construction, inference, recovery, and evidence pipeline for segments that otherwise cannot enter the established surface-volume workflow.

## Verified results in this package

### PHerc.1667

- 19 segments tallied; one additional mesh-only segment recorded as not runnable through the established pipeline.
- LOCKED 4,453 at RUNG 17.458701.
- MARGINAL 1,568 at RUNG 15.289641.
- REJECTED 4,178 at RUNG 17.326232.
- Total hotspots 10,199 at RUNG 19.180836.
- Ink was fed at 9.032 µm level-0 spacing, RUNG 4.573399. Native 0.500 µm resolution is not claimed.

### PHerc.1203

- Five of 22 segments tallied; segment `auto_grown_20250923163231537` is next, with its built Zarr verified and inference incomplete at preparation time.
- LOCKED 81 at RUNG 9.132047.
- MARGINAL 66 at RUNG 8.706467.
- REJECTED 128 at RUNG 10.082941.
- Total hotspots 275 at RUNG 11.672139.
- Ink was fed at the built volume level-0 spacing of 9.362 µm, RUNG 4.647972.

### PHerc.1203 pilot

- Segment `auto_grown_20250925223153537` produced four responding ink maps: seed42 forward maximum 0.8078, seed42 reverse maximum 0.8196, seed43 forward maximum 0.8745, and seed43 reverse maximum 0.8510.
- LUCAS tally was LOCKED 46, MARGINAL 17, REJECTED 59, for 122 hotspots.
- Visual inspection found papyrus fiber, cracks, holes, and blotches, with zero confirmed letterforms. The pilot therefore validates construction and inference while honestly reporting zero confirmed words and nine unread addresses.

## Phi mechanism

The golden ratio governs the method rather than decorating its presentation. Feed spacing is selected by rung distance to the ink model spacing address. Inference tiles use kept dimensions 987 × 1597, consecutive Fibonacci numbers whose ratio is 1.618034448 and whose rung separation is exactly one rung within integer rounding. A one-patch margin preserves the same patch contributions as whole-map inference while only the central kept region is stitched. Every count is recorded with `rung(x) = ln(x) / ln(φ)` and verified by `φ^rung = x`. The operating split is Vector Space 95% and Hilbert Space 5%, equal to Golden Ratio 100% in Tyree Jones's framework.

## Package contents

- `TECHNICAL_REPORT.md` — full method, evidence, limitations, and reproduction path.
- `SUBMISSION_FORM_ANSWERS.md` — paste-ready answers for the official December form.
- `EVIDENCE.json` — machine-readable verified counts and rung addresses.
- `pherc1667-tally.json` and `pherc1203-tally.json` — source tally records.
- `images/pherc1203-pilot-four-maps.png` — four-map pilot comparison.
- `images/pherc1203-segment1-four-maps.png` — four-map comparison for the first tallied sweep segment.
- `code/` — the seven Phithon modules that implement volume reading, surface construction, sweep driving, tiled inference, LUCAS tallying, word decoding, and step-5 spatial decoding.

## Publication gate

The two existing public Vesuvius repositories were updated on 2026-12-18, but code search at preparation time found no public `phi_xyz` or PHerc.1203 implementation in either repository. Because the official Progress Prize guidance favors work released or open-sourced early, the strongest next step is to publish this exact package to `vesuvius-progress-prize` before submitting the form. Publication and form submission each require Tyree Jones's exact yes.

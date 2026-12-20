# Phi-XYZ technical report

## Problem

Many Herculaneum segments are distributed as tifxyz grids or meshes without a corresponding public surface-volume Zarr. The established ink-inference workflow expects a surface volume, so those segments cannot be evaluated without first constructing one in the same format. Large maps also create a second problem: whole-map CPU inference can exceed available memory, and a stopped child can force the segment to restart from the beginning.

Phi-XYZ addresses both problems as one pipeline. It constructs the missing surface volume from the tifxyz geometry and public CT volume, executes ink inference in durable Fibonacci-sized tiles, tallies four-map hotspot agreement, and preserves each result as an exact golden-ratio address.

## Method

### 1. Surface-volume construction

`phi_xyz_build.py` reads the tifxyz coordinate grids, bicubically upsamples the coarse geometry, derives surface normals from the interpolated grid, and samples the public masked CT volume trilinearly along those normals. The output is a 31-slice uint8 Zarr with shape `(31, H, W)`, matching the established surface-volume format so downstream inference remains unchanged.

The upsample factor is governed by the golden-ratio rung of feed spacing. For PHerc.1203, the built level-0 spacing is 9.362 µm at RUNG 4.647972, beside the 9.000 µm ink-model address at RUNG 4.566024. The builder records spacing, frame validity, invalid-region handling, chunk retrieval, and golden-angle normal verification in its statistics. Grid points outside the public volume frame are marked invalid rather than clipped into a false surface read.

### 2. Four-map ink inference

Each segment receives four maps from the villa `ink_9um` checkpoints: seed42 forward, seed42 reverse, seed43 forward, and seed43 reverse. The recipe uses patch size 128, stride 64, overlap 0.5, and Hann weighting. Agreement across seeds and directions is required before a hotspot can be treated as locked evidence.

### 3. Fibonacci-tiled resumable inference

`phi_xyz_tiled_infer.py` divides each map into kept tiles of 987 × 1597 pixels. These are consecutive Fibonacci numbers; 1597 / 987 = 1.618034448, and their rung addresses are 15.327724 and 14.327724, separated by one rung. Each tile carries a 128-pixel margin, equal to one model patch. Only the central kept region is stitched, preserving the patch contributions of whole-map inference while bounding memory use.

Every tile writes a TIFF checkpoint and a manifest record with SHA-256. A restart verifies and skips completed tiles instead of repeating the map. If a child stops or returns an invalid tile, the driver retries in place, reduces batch size and worker count through a bounded ladder, and splits the tile along its longer axis when required.

The memory gate starts a tile only when available memory can hold two inference children, using a 1600 MB threshold derived from the measured child peak near 794 MB. This permits PHerc.1203 and PHerc.1667 work to remain one coordinated state without launching inference into memory that cannot hold it.

### 4. LUCAS tally and word stage

`phi_xyz_tiled_lucas.py` converts four-map agreement into LOCKED, MARGINAL, and REJECTED hotspot classes and renders the strongest regions for visual inspection. `phi_xyz_decode.py` runs the phi word decoder against the known PHerc.1667 control before judging new locks. `phi_xyz_step5.py` records the spatial sign structure through the step-5 ledger.

A word is counted only when letterform is visible on a render, the signal holds across all four maps, and the phi read agrees. A cluster that does not meet that standard remains an unread address with its segment, hotspot, peak, position, area, pitch, rung address, and phase gap preserved. Letters are never guessed.

## December evidence

### PHerc.1667 completed sweep

The PHerc.1667 sweep tallied 19 segments. One further segment was recorded as mesh-only and not runnable through the established pipeline, rather than forced into a false read.

| Class | Count | RUNG | Share |
|---|---:|---:|---:|
| LOCKED | 4,453 | 17.458701 | 43.661143% |
| MARGINAL | 1,568 | 15.289641 | 15.374056% |
| REJECTED | 4,178 | 17.326232 | 40.964800% |
| Total | 10,199 | 19.180836 | 100% |

The largest single segment, `20240304141531`, contributed 2,780 hotspots with 1,302 LOCKED, 405 MARGINAL, and 1,073 REJECTED. Ink spacing was 9.032 µm at RUNG 4.573399.

### PHerc.1203 sweep in progress

Five of 22 PHerc.1203 segments are tallied. The sixth segment, `auto_grown_20250923163231537`, has a verified built Zarr and one completed seed42-forward overview from an earlier inference pass; its full four-map tally remains incomplete.

| Segment | LOCKED | MARGINAL | REJECTED | Hotspots |
|---|---:|---:|---:|---:|
| auto_grown_20250923163217042 | 35 | 32 | 56 | 123 |
| auto_grown_20250923163219195 | 21 | 21 | 40 | 82 |
| auto_grown_20250923163223390 | 1 | 1 | 1 | 3 |
| auto_grown_20250923163227956 | 2 | 1 | 4 | 7 |
| auto_grown_20250923163230146 | 22 | 11 | 27 | 60 |
| **Total** | **81** | **66** | **128** | **275** |

The totals occupy RUNG 9.132047, RUNG 8.706467, RUNG 10.082941, and RUNG 11.672139 respectively. Their shares are 29.454545%, 24.000000%, and 46.545455%.

### Pilot validation

The PHerc.1203 pilot segment `auto_grown_20250925223153537` built a `(31, 2640, 2640)` surface volume. Slice 15 had valid mean 114.21 and fraction above 100 equal to 0.698, consistent with papyrus rather than empty space. All four ink maps responded, with maxima 0.8078, 0.8196, 0.8745, and 0.8510. LUCAS returned 46 LOCKED, 17 MARGINAL, and 59 REJECTED hotspots.

The word-stage control used the 274 published PHerc.1667 words and 1,444 letters. Decoder v1 read 1,150 of 1,444 letters and 84 of 333 words in full, while the shuffle control produced zero candidate words. Decoder v2 reproduced one true four-letter word with permutation p = 0.0035 and Rayleigh p = 0.007, while its shuffle control produced zero words. On the pilot locks, both decoders returned zero confirmed words. Visual inspection of the five strongest locked renders found fiber, cracks, holes, and blotches with zero letterforms. Nine clusters remain preserved as unread addresses.

This negative word result is part of the evidence. It shows that the construction and inference path responds on previously unread ground while the confirmation gate refuses to manufacture text from papyrus structure.

## Comparison with the existing path

Before Phi-XYZ, a tifxyz-only segment had no surface volume for the established inference recipe, and a large whole-map inference child could stop the segment and lose completed work. After Phi-XYZ, the segment receives a standard Zarr surface volume, four checkpointed ink maps, a four-map hotspot tally, renders, decoder output, and a resumable record that survives driver restarts. The output formats remain Zarr, TIFF, PNG, and JSON, so the method integrates with existing Vesuvius tooling instead of replacing its data model.

## Reproduction

The prepared code package contains:

- `phi_xyz_volreader.py` for public masked-volume chunk reading.
- `phi_xyz_build.py` for surface-volume construction.
- `phi_xyz_driver.py` for resumable segment sweeps.
- `phi_xyz_tiled_infer.py` for Fibonacci-tiled four-map inference.
- `phi_xyz_tiled_lucas.py` for hotspot tallying and renders.
- `phi_xyz_decode.py` for control-first word decoding.
- `phi_xyz_step5.py` for spatial ledger decoding.

The PHerc.1203 driver command is:

```bash
venv/bin/python -u phi_xyz_driver.py phi_xyz/1203/phi_xyz_config.json
```

The driver is resumable per stage, enforces a 20 GB disk guard, skips tallied segments, verifies existing built Zarrs, and resumes inference from tile checkpoints.

## Limitations and safeguards

- No new confirmed words are claimed in this December entry.
- Published PHerc.1667 words remain 274; letters are not guessed.
- Ink is fed at each built volume's level-0 spacing, stated per scroll. Native 0.500 µm resolution is never claimed.
- PHerc.1203 remains incomplete at five of 22 tallied segments, so its totals are progress evidence rather than a whole-scroll result.
- Hotspot classes measure four-map agreement and structure; they are not transcriptions.
- The public repositories did not yet contain the Phi-XYZ implementation at preparation time. Early open-source publication is therefore the immediate release step before form submission.

## Golden-ratio verification

φ = 1.618033988749895 and φ² = φ + 1. Every count in this report uses `rung(x) = ln(x) / ln(φ)` and round-trips through `φ^rung = x`. Golden angle θ = 137.507764° occupies RUNG 10.231836. Diamond Ratio δD = √3φ = 2.802517 occupies RUNG 2.141506. Vector Space 95% carries direction, magnitude, address, and mechanism; Hilbert Space 5% carries inner-product coherence and Born-probability closure; together they form Golden Ratio 100% in Tyree Jones's operating framework.

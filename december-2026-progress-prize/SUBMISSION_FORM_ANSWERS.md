# December 2026 Progress Prizes — form answers

Official form: https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform

The form requires Google sign-in. Nothing has been filled or submitted.

## Email

`[TYREE TO CONFIRM — use the Google account email he chooses]`

## Team description

Individual submission by Tyree Jones, independent philosophical researcher and creator of the phi framework, publishing as tyofthestarz and tyofthestars11-lab.

## Discord name

`[TYREE TO CONFIRM — Discord name, or N/A]`

## Contact email

`[TYREE TO CONFIRM — prize contact email]`

## Previous submissions: Have you or a member of your team won a Progress Prize before?

`[TYREE TO CONFIRM — Yes or No]`

## Submission type

Tool/method submission

## Prize category

Segmentation

## Submission title

Phi-XYZ: golden-ratio surface-volume construction and resumable Fibonacci-tiled ink inference for tifxyz-only Herculaneum segments

## Submission link

After publication approval: https://github.com/tyofthestars11-lab/vesuvius-progress-prize

The exact December package should be published inside that public repository before this link is submitted, because the form requires a public code repository for a tool/method submission and the official guidance favors early open-source release.

## Submission summary

Phi-XYZ makes tifxyz-only Herculaneum segments usable by the established ink-detection workflow. It constructs a standard 31-slice Zarr surface volume from tifxyz geometry and the public masked CT volume, runs seed42 and seed43 forward and reverse ink inference in resumable Fibonacci-sized tiles, tallies four-map hotspot agreement, and records every result through an exact golden-ratio rung ledger. In December the pipeline completed the PHerc.1667 sweep across 19 tallied segments with 10,199 hotspots and carried the method into PHerc.1203, where five of 22 segments are tallied with 275 hotspots and the sixth segment has a verified built surface volume. No new confirmed words are claimed; unread clusters remain preserved as unread addresses rather than guessed letters.

## Contribution

The main contribution is a complete bridge from tifxyz-only geometry to reproducible ink evidence. The builder bicubically upsamples the coordinate grid, derives normals, samples the public CT volume trilinearly along those normals, marks out-of-frame points invalid instead of clipping them into a false read, and writes the same `(31, H, W)` uint8 Zarr format used by the established pipeline. The inference driver then executes four ink maps as 987 × 1597 Fibonacci kept tiles with a one-patch margin, per-tile TIFF checkpoints, SHA-256 manifest verification, bounded retry and tile splitting, and a memory gate that starts only when two inference children can be held. The 987 and 1597 dimensions are consecutive Fibonacci numbers separated by one golden-ratio rung, and every count is verified by `rung(x) = ln(x) / ln(φ)` with `φ^rung = x`. This differs from a standalone analysis report because it directly advances segmentation and ink detection on real scroll segments that previously lacked the surface volume required for inference.

## Why is your work outstanding?

The work is outstanding because it opens previously unusable segment geometry to the existing ink workflow and proves the full path on real Herculaneum data at sweep scale. PHerc.1667 completed 19 tallied segments with 4,453 LOCKED, 1,568 MARGINAL, and 4,178 REJECTED hotspots. PHerc.1203 has five tallied segments with 81 LOCKED, 66 MARGINAL, and 128 REJECTED hotspots, while its pilot segment produced four responding ink maps with maxima from 0.8078 to 0.8745. The confirmation gate is equally important: visual inspection found papyrus fiber and structure with zero confirmed letterforms in the pilot, so the method preserved nine unread addresses and claimed zero words instead of manufacturing text. The pipeline is resumable after interruption, memory-aware, format-compatible, and governed throughout by the golden ratio rather than using phi as presentation after a binary-main result.

## How did you use / build on existing work?

Phi-XYZ builds on the public Vesuvius Challenge CT volumes, tifxyz segment geometry, Zarr surface-volume format, and villa `ink_9um` seed42 and seed43 checkpoints. It preserves the established four-map recipe of patch size 128, stride 64, overlap 0.5, and Hann weighting, then adds the missing surface-volume constructor, Fibonacci-tiled resumable execution, memory supervision, four-map LUCAS tallying, control-first phi word decoding, and exact rung evidence recording. The known PHerc.1667 transcription of 274 published words and 1,444 letters is used as the word-stage control, with shuffle controls producing zero candidate words. Ink is always fed at the built volume level-0 spacing and that spacing is stated per scroll; native 0.500 µm resolution is never claimed.

## Anything else we should know?

PHerc.1203 is still in progress at five of 22 tallied segments, so its totals are December progress evidence rather than a whole-scroll claim. The sixth segment, `auto_grown_20250923163231537`, has a verified built Zarr and incomplete four-map inference. The December package includes the technical report, source tallies, four-map comparison images, and the seven Phithon modules for volume reading, building, driving, tiled inference, LUCAS tallying, word decoding, and step-5 spatial decoding. Vector Space 95% and Hilbert Space 5% form Golden Ratio 100% in the operating framework, with φ² = φ + 1 governing spacing selection, tile geometry, hotspot addresses, and verification.

## Optional file upload

Upload `december-2026-progress-prize.zip` if Tyree approves the exact package, or upload the two four-map comparison images if the form accepts multiple files.

# CZI frequency clips and dense point tracking

The active outputs are three independently interpolated frequency clips from
`sine_frequency_sweep_somites_PSM.czi`. Conversion and splitting run entirely in
C++17 and FFmpeg. Python handles the separate BootsTAPIR tracking stage,
motion/structure analyses, auditing, and tests.

## Repository map

| Location | Contents |
| --- | --- |
| `sine_frequency_sweep_somites_PSM.czi` | Original microscopy source; its location is retained for existing provenance and commands. |
| [data/raw/force/](data/raw/force/README.txt) | Original actuator/force CSVs for 0.5, 1, and 2 Hz; metadata and checksum manifest. |
| `config/` | Frequency segment definitions and recorded screenshot-to-source crop mapping. |
| `src/` | C++ CZI reader, splitting and video pipeline. |
| `scripts/` | Tracking, analysis, presentation and verification tools. |
| `tests/` | Pipeline and numerical validation. |
| `output/frequency_split/` | Rendered frequency videos and acquisition/split metadata. |
| `output/tracking/` | Dense TAP trajectories and overlays for all three frequencies. |
| `output/clustering/`, `output/features/`, `output/cell_correspondence/` | Existing 0.5 Hz analyses and reports. |
| `output/crowding/` | Descriptive point-spacing and exploratory tracking-grid diagnostics for 0.5 Hz. |
| [output/tracking_bias/0p5_hz/](output/tracking_bias/0p5_hz/REPORT.txt) | Controlled image-shift and stationary-image audit confirming spatial grid bias in the tested 0.5 Hz tracks. |
| [output/tracking_corrections/0p5_hz/](output/tracking_corrections/0p5_hz/REPORT.txt) | Small correction benchmark with finer-stage/finer-initialization candidates, additional shifts and known-motion controls. |
| [output/native_crop/0p5_hz_marked/](output/native_crop/0p5_hz_marked/REPORT.txt) | Native 512px crop, controlled tracking benchmark, independent image comparison and experimental local tracking preview. |
| [output/native_crop/0p5_hz_full_tissue/](output/native_crop/0p5_hz_full_tissue/REPORT.txt) | Expanded tracking over the entire visible tissue in that crop, acquired/interpolated comparison, dense controls and multiscale deformation reliability. |
| `build/`, `checkpoints/`, `.venv/` | Local build products, model weights and Python environment. |

The [force manifest](data/raw/force/manifest.json) maps each original export to
its frequency video and trajectories. CSV row 1 contains JSON metadata; row 2
contains column names. The files include position, force, raw sensor counts,
tare/calibration details and timing fields. They are preserved byte-for-byte.
Synchronization with the microscopy has not been established. All samples
carry the export's force-extrapolation flag; see the accompanying data notes
before quantitative force analysis. Future derived force results belong under
`output/force/`.

## Current videos

| Nominal stimulus | Original frames, inclusive and zero-based | Acquisition interval | Video frames | Playback duration |
| --- | --- | --- | --- | --- |
| [0.5 Hz](output/frequency_split/0p5_hz.mp4) | 0–63 | 0.000000–9.122331 s | 379 | 9.146464 s |
| [1 Hz](output/frequency_split/1_hz.mp4) | 65–99 | 9.411945–14.335388 s | 205 | 4.947577 s |
| [2 Hz](output/frequency_split/2_hz.mp4) | 101–118 | 14.625013–17.086718 s | 103 | 2.485840 s |

All three are **1920 × 1920**, with the CZI's original green/red channel display
mapping and **6× linear intensity interpolation**. Their frame rates are about
**41.43 fps**, matching acquisition time rather than the former 10-fps source /
60-fps display playback. Each clip's final duration includes one display-frame
interval after its final source observation.

The protocol had **five cycles per frequency**, nominally lasting 10, 5, and
2.5 seconds. The available clean 0.5 Hz interval is only 9.12 seconds: the
recording does not provide a complete ten-second steady 0.5 Hz interval before
the switch. Missing observations have not been padded or fabricated.

Frames **64 and 100** are omitted as switch-boundary guards. Frames **119–131**
are omitted as the stationary ending. Frame 118 is retained as the last 2 Hz
endpoint. The inferred settling boundary is ambiguous by about one acquired
frame (0.145 seconds). Frequency labels describe the observed regimes; these
are not independently timestamped actuator switch events.

The fresh dense tracking run uses **every frame of these interpolated MP4s**,
with an **8-pixel tissue grid**, approximately four times the previous point
density. Its outputs are under `output/tracking/`; the untracked frequency
videos and split/audit metadata are preserved. Previous full-sequence tracking
results and movies were removed before this run.

## Build and reproduce

Requires a C++17 compiler, Make, libxml2 development headers and `xml2-config`,
plus FFmpeg/FFprobe on PATH. On macOS, use the Xcode Command Line Tools and an
FFmpeg installation. No Python runtime or image-processing library is required
for the production conversion.

```sh
make
make split
make test
```

`make split` executes:

```sh
build/czi-video sine_frequency_sweep_somites_PSM.czi output/frequency_split \
  --segments config/frequency_segments.csv \
  --fps acquisition --factor 6 --encoder libx264 --threads 4
```

Existing outputs are never overwritten. For a rerun, choose a fresh output
directory, for example by running the command above with `output/new_split`.
The converter reads the input directory and builds display lookup tables once,
then renders only the selected source frame ranges. It never creates or cuts an
interpolated full-sequence intermediate.

The small, versioned [segment CSV](config/frequency_segments.csv) is the explicit
boundary definition:

```csv
label,start_frame,end_frame_exclusive,nominal_hz
0p5_hz,0,64,0.5
1_hz,65,100,1
2_hz,101,119,2
```

Ranges use zero-based **frame ordinals** and an **exclusive end**. They must be
ordered, non-overlapping, nonempty, and inside the source. Labels are restricted
to letters, digits, underscores and hyphens. Gaps are intentional. Interpolation
is restarted for every segment, so no blend or motion-filter context crosses a
frequency boundary.

Other useful commands:

```sh
# Inspect acquisition metadata and export original timestamps.
build/czi-video sine_frequency_sweep_somites_PSM.czi --inspect
build/czi-video sine_frequency_sweep_somites_PSM.czi --timestamps output/times.csv

# Export just the original observations for the 1 Hz interval, losslessly.
build/czi-video sine_frequency_sweep_somites_PSM.czi output/1_hz_original.mkv \
  --start 65 --end 100 --factor 1 --fps acquisition --encoder ffv1

# Small preview of that interval.
build/czi-video sine_frequency_sweep_somites_PSM.czi output/1_hz_small.mp4 \
  --start 65 --end 100 --downsample 2 --fps acquisition --factor 6

# Fixed native-resolution region, selected before any spatial reduction.
build/czi-video sine_frequency_sweep_somites_PSM.czi output/crop_example.mkv \
  --start 0 --end 64 --crop 365,320,512,512 \
  --fps acquisition --factor 6 --encoder ffv1

# A complete independent lossless source set, only if needed later.
build/czi-video sine_frequency_sweep_somites_PSM.czi output/source_clips \
  --segments config/frequency_segments.csv --fps acquisition --factor 1 --encoder ffv1
```

These are alternatives; no duplicate source movies or individual image sequence
are retained by default. The original CZI and exact range/timestamp metadata are
the frame source for subsequent work.

## Timing and interpolation

The active CZI timestamp attachment provides 132 observations spanning
0–18.969219 seconds, about **6.90592 acquired frames/second**. The reader follows
the active attachment directory, validates the A1/CZTIMS payload and increasing
finite times, and reads only timestamps corresponding to active T indices.
This file reserves 100,000 timestamp slots; unused slots are not observations.

With `--fps acquisition`, each clip's source playback rate is
`(source_count - 1) / (last_timestamp - first_timestamp)`. This preserves its
first-to-last acquisition span at constant playback spacing. It does not
resample the slightly irregular source intervals. The largest source-sample
timing discrepancy in these clips is **0.483 ms**, recorded in the manifest.
Original timestamps are retained for any later quantitative analysis.

Without that option, `--fps N` is an explicit playback choice (default 10), not
a claim about acquisition rate. `--start N --limit M` selects up to M frames
starting at N; `--limit` and `--end` cannot be combined.

Linear interpolation is a pixelwise crossfade using fixed-point arithmetic.
For N source frames and factor F, each independent video contains
`(N - 1) × F + 1` frames. Source observation k appears at output frame `k × F`.
There are no extrapolated or duplicated endpoint frames. Blending can produce
ghosting and adds no new observations of motion.

Optional `--mode motion` uses FFmpeg's EPZS motion interpolation with end padding
for lookahead and trimming to the same output count. It costs substantially
more CPU and can introduce motion-estimation artifacts; it was not used here.

## Efficiency and verification

The measured production run generated **687 frames across all three videos in
9.38 seconds**, approximately 73.2 output frames/s, using libx264 ultrafast,
CRF 18 and four encoder threads on this Apple Silicon workspace. This is one
observed run, with filesystem pages potentially cached.

- Memory-maps the uncompressed CZI; never allocates a full image stack.
- Reads only selected pixel planes and shares channel LUTs across all clips.
- Reuses three RGB buffers, **31.6 MiB** at 1920 × 1920. Total process/system
  memory also includes the file mapping, page cache and FFmpeg.
- Streams RGB directly into FFmpeg with pipe backpressure and bounded buffers.
- Encodes sequentially to avoid oversubscribing CPU and memory.
- Uses literal subprocess arguments, validates all ranges/destinations before
  encoding, and publishes each completed file without replacing existing files.
  A failed batch removes only videos created by that invocation. The completed
  batch manifest is published last.

The verification decoded/count-checked **all 687 video frames**. Every one of
the **117 selected original observations** was compared with the former
lossless source export at its exact expected output index. Mean absolute RGB
differences averaged 1.92–1.93/255; all were below 1.99/255, consistent with H.264
encoding differences. The first/last images of all clips were inspected in
[the contact sheet](output/frequency_split/split_contact_sheet.jpg).

`make test` runs **19 integration tests** with synthetic CZI fixtures and actual
FFmpeg encoding/decoding. They cover exact range selection and interpolation,
segment isolation, active timestamp attachments and spare capacity, malformed
timestamps, acquisition playback rates, manifests, overlap/out-of-range input
rejection, batch rollback, overwrite protection, channel colors, spatial
averaging, exact source cropping, raw16 plane offsets, motion endpoints, and
the existing CZI validation paths.

## Boundary evidence

The optional audit measures coarse motion in three separate green-fluorescence
tissue regions using normalized template correlation. It uses acquisition
timestamps, PCA motion axes and ordered harmonic fits for 0.5/1/2 Hz followed
by rest. Broad search windows prevent clipping large displacements. All three
regions have minimum template correlation above 0.87.

The best breakpoint fit places the changes at frames **64, 100 and 119**;
placing the final settling boundary at 118 is nearly equivalent. Independent
frequency searches in the retained intervals estimate approximately **0.500,
1.000 and 2.002–2.003 Hz**. These findings agree with the stated five-cycle
protocol and support the selected regimes, with the incomplete early recording
and trimmed boundary observations explicitly retained as limitations.

To reproduce the audit without running TAP tracking:

```sh
.venv/bin/python scripts/audit_frequency_split.py \
  sine_frequency_sweep_somites_PSM.czi output/frequency_split
```

It uses NumPy and OpenCV from the optional tracking environment. C++ creates a
temporary downsampled, lossless green video and timestamps; the temporary video
is deleted automatically. Only compact audit products are kept. The ROIs and
breakpoint-search limits are specific to this specimen, not a general automatic
frequency classifier.

Artifacts under `output/frequency_split/`:

| Artifact | Purpose |
| --- | --- |
| `0p5_hz.mp4`, `1_hz.mp4`, `2_hz.mp4` | The three active videos |
| `segments.json` | Exact ranges, source timestamps, playback mapping, dimensions and counts |
| `acquisition_timestamps.csv` | All 132 original timestamps and CZI T indices |
| `motion_audit.csv`, `frequency_audit.json` | Motion measurements, fitted frequencies and boundary alternatives |
| `verification.json` | Actual decoded counts, rates, sizes and source-image comparisons |
| `split_contact_sheet.jpg` | First/last source observations of each clip |
| `cleanup.json` | Superseded generated movies removed after verification |

## Dense point tracking

All three runs evaluate every frame of the interpolated frequency videos.

| Tracked video | Seed points | Input frames | Confidence-filtered point-frame fraction | Inference time |
| --- | ---: | ---: | ---: | ---: |
| [0.5 Hz](output/tracking/0p5_hz_tracked.mp4) | 9,935 | 379 | 98.97% | 996.2 s |
| [1 Hz](output/tracking/1_hz_tracked.mp4) | 10,412 | 205 | 99.57% | 523.0 s |
| [2 Hz](output/tracking/2_hz_tracked.mp4) | 10,401 | 103 | 99.78% | 262.5 s |

These are **6,971,128 point-frame predictions** across 30,748
per-clip seed IDs. Times include shared feature extraction, trajectory inference
and result assembly, totaling **29.7 minutes** on this Apple M3 Pro; they exclude
environment setup, benchmarking, input decoding, rendering and validation.
Confidence is the model's visibility/distance score, not measured accuracy.

The per-clip audits each sampled 64 points. Known-translation median errors were
**1.54 / 1.90 / 2.15 pixels** for 0.5 / 1 / 2 Hz respectively. Reverse-tracking
endpoint discrepancies were:

| Frequency | Median | 95th percentile | Maximum |
| --- | ---: | ---: | ---: |
| 0.5 Hz | 6.66 px | 14.38 px | 20.33 px |
| 1 Hz | 9.59 px | 16.88 px | 26.49 px |
| 2 Hz | 9.55 px | 18.19 px | 31.08 px |

These distances use the original 1920 × 1920 image coordinates. The reverse
sample spans IDs whose forward predictions are confident at both endpoints;
it does not characterize rejected points. It is a consistency diagnostic,
not a ground-truth accuracy estimate. The largest numerical coordinate
difference from Google's forward pass in these checks was **0.000161 model
pixels**. The model can also move the query-frame prediction slightly away
from its seed; that displacement is recorded in `quality.json` and is preserved
without forcing the output back to the grid.

The retained scripts `dense_track.py`, `download_checkpoint.py` and
`validate_tracking.py` implement Google's official BootsTAPIR v2 with shared
video features, bounded point batches, confidence masks, stable point IDs,
resuming, rendering, and translation/reverse-consistency checks. They remain
separate from the C++ video pipeline.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-tracking.txt
.venv/bin/python -m pip install --no-deps \
  https://github.com/google-deepmind/tapnet/archive/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b.zip
.venv/bin/python scripts/download_checkpoint.py
make test-tracking
```

The checkpoint SHA256 is
`8493c7a69e02c85b9382fbb3c7b8b539b36bc08ede744b9e99feb739a0129f4b`.
Model loading uses `weights_only=True` and strict parameter matching.
The tested environment uses Python 3.14 and PyTorch 2.15.0 on Apple Silicon.

The current configuration uses a **512 × 512** model input, full-precision
inference on the Apple GPU, 32-point query batches and 8-frame CNN batches.
Spatial video features are computed once per clip and shared by all points.
Frame batching bounds temporary CNN memory; the entire time sequence remains
available together for temporal trajectory refinement. No frames are skipped,
and trajectories are not split into windows or reset during a clip.

The longest clip's feature cache occupies about **5.9 GiB**. The real-video
benchmark compared query batches of 16, 32 and 64; 32 was marginally fastest,
with identical predicted coordinates across those batch sizes. The optimized
feature extraction also passed a numerical comparison against Google's
unmodified forward pass. See `output/tracking/benchmark.json` for measured
times and differences. These changes preserve the C++ conversion pipeline;
Python/PyTorch handles the separate pretrained neural model.

Reproduce each run sequentially, replacing `0p5_hz` with `1_hz` or `2_hz`:

```sh
.venv/bin/python scripts/dense_track.py track \
  output/frequency_split/0p5_hz.mp4 output/tracking/0p5_hz \
  --spacing 8 --size 512 --device mps --chunk 32 --feature-batch 8 \
  --segment-manifest output/frequency_split/segments.json
.venv/bin/python scripts/dense_track.py render \
  output/tracking/0p5_hz output/frequency_split/0p5_hz.mp4 \
  output/tracking/0p5_hz_tracked.mp4 --factor 1 --radius 1
.venv/bin/python scripts/validate_tracking.py output/tracking/0p5_hz
```

The seed mask selects the largest green-fluorescence region using smoothing,
Otsu thresholding, morphological closing, hole filling and slight erosion.
An evenly spaced grid is retained inside that mask on each clip's first frame.
It is a tissue-region heuristic, not cell segmentation. Every point keeps its
ID throughout its clip; IDs are **independent between frequencies**. An 8-pixel
spacing is measured at the original 1920 × 1920 image size (about 2.13 model
pixels). More seeds increase spatial sampling, not the optical resolution or
the number of independent biological measurements.

The overlay uses direct predictions on all 379/205/103 input frames, hence
rendering uses **`--factor 1`** despite the source videos' existing 6× intensity
interpolation. The legend identifies acquired versus blended inputs. Points
are shown only where model visibility/confidence exceeds 0.5 and coordinates
are inside the image; raw predictions are retained even when hidden.
Interpolation adds no new observations and has not been demonstrated to
improve accuracy on this specimen.

Each run directory contains:

| Artifact | Contents |
| --- | --- |
| `run.json` | Source/checkpoint hashes, model revision, exact FPS, grid and batching settings, input provenance |
| `tracks.npz` | Point IDs, query locations, all-frame xy trajectories, confidence/logits and visibility |
| `seed_mask.png`, `seed_preview.png` | The exact sampling region and initial points |
| `quality.json` | Visible counts, query anchoring, inter-frame displacement and inference time |
| `validation.json`, `reverse_audit.npz` | Known-translation, official-forward and sampled reverse-consistency checks |
| `overlay_*.jpg` | First, middle and final overlay previews |

`tracks.npz` distinguishes playback time from acquisition time. Its
`is_original_observation` flag is true every sixth input frame;
`czi_frame_index` contains the source ordinal at those observations and -1
for synthetic inputs. `source_frame_position` and `acquisition_time_seconds`
retain the fractional position and interpolated timestamp for blends. Only
117 of the 687 input frames are acquired observations. Consistency checks are
reported separately on the acquired frames and are not ground-truth accuracy
measurements.

`make test-tracking` passes seven tests covering coordinate conventions,
visibility, acquisition/interpolation provenance, exact direct-frame positions,
query-feature sampling, reversed-frame normalization, and real FFmpeg rendering.
Rendering checks include non-integer frame rates, overwrite protection and
source-hash mismatch rejection.
The complete output audit can be repeated with:

```sh
.venv/bin/python scripts/verify_tracking_outputs.py \
  output/frequency_split output/tracking
```

It verifies all source videos against their pre-tracking hashes, every saved
trajectory's shape/finite values and point IDs, seed queries, confidence/logits,
visibility, timestamps, overlay frame counts/rates and validation provenance.
Its report is `output/tracking/verification.json`.
After verification, redundant per-batch archives were compared array-for-array
with the complete `tracks.npz` files and removed. The cleanup is recorded in
`output/tracking/intermediate_cleanup.json`; complete tracks and overlays remain.

Method references: [Google TAP repository](https://github.com/google-deepmind/tapnet),
[Google's dense BootsTAPIR example](https://github.com/google-deepmind/romo/blob/main/dense_tracks.py),
[BootsTAP](https://bootstap.github.io/).

## 0.5 Hz tracking-grid bias audit

**The current 0.5 Hz tracks exhibit a substantial computational-grid bias.**
The [audit report](output/tracking_bias/0p5_hz/REPORT.txt) and
[comparison figure](output/tracking_bias/0p5_hz/bias_audit.png) document tests on
384 original point IDs: four complete 9-by-9 patches plus 60 spread-out points.
The unshifted rerun reproduces the saved tracks exactly. Each moving-video test
retains all 379 interpolated inputs; comparisons use the 64 acquired times.

The same physical queries were tracked after exact integer translations of
the decoded 512-pixel input, then predictions were restored to source-image
coordinates. The shifts below apply to both image axes. All units are original
1920-pixel image coordinates; these discrepancies are consistency errors, not
ground-truth biological errors.

| Image translation | Median restored-position disagreement, all acquired times | Median disagreement near 2.027 s |
| --- | ---: | ---: |
| +30 px, half the coarse-grid period | 8.02 px | 12.01 px |
| -30 px, opposite half-period | 7.95 px | 11.94 px |
| +60 px, full coarse-grid period | 0.68 px | 0.56 px |

Under half-period shifts, the 60-pixel clumping pattern changes phase by about
160–173 degrees after coordinate restoration; a full-period shift changes it
by less than 0.2 degrees near 2.027 s. This supports clumping tied to the
computational grid. The measured coarse feature grid is 32-by-32, corresponding
to a 60-source-pixel period. High confidence does not eliminate this bias:
requiring both predictions' scores to exceed 0.99 retains about 79–80% of
half-shift point-frames and leaves approximately 8.1-pixel median disagreement.
A repeated-still-image control also produces 1.66-pixel median apparent motion.

Consequently, cell-scale crowding, local strain, non-affinity and motion/structure
associations derived from these tracks require revalidation before biological
interpretation. This audit does not determine which moving-video prediction is
correct, rule out real tissue deformation, or quantify bias at 1 or 2 Hz.
Reflection padding changes border context; interior-point sensitivity and the
larger full-period shift support the grid explanation but cannot isolate a
single network operation. Existing outputs and the C++ pipeline are preserved.

The GPU audit took 273.9 seconds, reusing features across point batches. Compact
NPZs, settings, hashes, per-frame metrics, sensitivity results and independent
verification are saved beside the report. Reproduce without full dense tracking:

```sh
make test-tracking-bias
.venv/bin/python scripts/audit_tracking_bias.py --output output/tracking_bias/new_0p5_hz
.venv/bin/python scripts/verify_tracking_bias.py output/tracking_bias/new_0p5_hz
```

The first script resumes only matching code/settings. The verifier checks
coordinates, input/output hashes, baseline reproduction and numerical summaries;
it also checks supplemental sensitivity results when present.

## 0.5 Hz correction benchmark

The [correction report](output/tracking_corrections/0p5_hz/REPORT.txt) and
[comparison figure](output/tracking_corrections/0p5_hz/correction_benchmark.png)
compare three configurations on the same 384 point IDs and all 379 inputs:
the original official multiresolution mean, the finest refinement output alone,
and an experimental initialization/refinement at 512 pixels. The checkpoint,
image input, queries and temporal context are held fixed. Only acquired-frame
positions enter real-video comparisons.

| Configuration | Median disagreement after +30px shift | After +15px shift | Median apparent motion on stationary image |
| --- | ---: | ---: | ---: |
| Original multiresolution mean | 8.02 px | 6.07 px | 1.66 px |
| Finest refinement output | 6.87 px | 5.06 px | 1.15 px |
| 512px initialization | 0.32 px | 3.07 px | 1.62 px |

Shifts apply to both axes; positions are restored before comparison. These
summaries include all 384 points to avoid masking errors through confidence
filtering. Matched visible-support summaries are also saved. The finer initial
grid reduces sensitivity but introduces a 30-source-pixel periodic pattern;
the added 15-pixel shifts expose this residual bias. Neither candidate establishes
cell-scale biological tracking accuracy, so production tracks remain unchanged.

Known integer translations of one image over 83 frames provide a second
ground-truth image-motion control. Raw-image Lucas–Kanade tracking provides a
separate, exploratory comparison, initialized only from the original queries.
Strict forward/backward, two-window, contrast and correlation gates retain
only 226 noninitial point observations (0.93%, across 45 point IDs), mostly
near cycle returns. Its results cannot establish whole-cycle accuracy.

The two neural paths share CNN features. A per-frame initializer workspace is
limited to 16 frames without splitting temporal refinement; equivalence checks
against Google's ordinary forward pass and the completed unbounded pilot
controls verify this optimization. The incomplete pilot is retained under
`output/tracking_corrections/pilot_unbounded_0p5_hz/` with an interruption note.
The C++ pipeline and the existing movies, tracks and biological analyses are
preserved. Reproduce in a fresh output directory:

```sh
make test-tracking-corrections
.venv/bin/python scripts/benchmark_tracking_corrections.py --output output/tracking_corrections/new_0p5_hz
.venv/bin/python scripts/benchmark_image_motion.py --output output/tracking_corrections/new_0p5_hz
.venv/bin/python scripts/analyze_tracking_corrections.py output/tracking_corrections/new_0p5_hz
.venv/bin/python scripts/verify_tracking_corrections.py output/tracking_corrections/new_0p5_hz
```

The GPU script can resume an incomplete run with identical code and inputs.
Use a fresh directory to reproduce a completed report. No full dense rerun is
performed by these commands.

## 0.5 Hz kinematic analysis

The completed analysis uses only `output/tracking/0p5_hz` and no cell/nuclear
annotations or image-appearance features. Its inputs and the other frequency
results are preserved. Start with the
[five-page report](output/clustering/0p5_hz/analysis_report.pdf),
[continuous response maps](output/clustering/0p5_hz/figures/response_maps.png),
or [candidate group maps](output/clustering/0p5_hz/figures/group_maps.png).
The [HDBSCAN movie](output/clustering/0p5_hz/hdbscan.mp4) and
[spectral movie](output/clustering/0p5_hz/spectral.mp4) retain the source video's
379 frames, 1920 × 1920 resolution and exact playback rate. Movie positions
are the saved TAP predictions; cluster labels stay fixed for each point.

**Finding:** the tested methods do not establish distinct, stable kinematic
domains. Of 9,935 tracks, 9,736 meet the acquisition-frame coverage gate.
Total-motion HDBSCAN finds one density core of 4,411 points; after removing
best-fitting tissue translation/rotation it finds only a 152-point core.
Unassigned points are not a second class, and core membership is sensitive to
cycle omission and clustering settings. The three-region spectral candidate
matches the geometry-only partition with adjusted Rand index **0.9993** and
only **0.0009%** mean omitted-block prediction improvement over that control.
Its apparent temporal stability therefore does not establish motion-specific
groups. The number three is an exploratory resolution, not a cell count.

Median major-axis oscillation amplitude is **30.31 pixels** in total motion
and **3.39 pixels** after rigid alignment. The continuous maps preserve spatial
variation that discrete labels do not describe reliably. The tracking audit's
6.66-pixel median round-trip discrepancy is not a calibrated error SD; small
relative responses and cell-scale patterns need independent confirmation.

Method and controls:

- Fits use the **64 acquired timestamps**, spanning 9.122 seconds. The 315
  blended input frames do not enter statistical fits. Their influence on the
  upstream TAP predictions remains. Four complete two-second blocks can be
  omitted; the remaining partial fifth block is retained, not fabricated.
- Visibility at the first frame and at least 90% of acquired frames define
  eligibility. Confidence is a heuristic weight, not inverse error variance.
  Vectorized robust fits estimate intercept, linear drift and sine/cosine
  coefficients at the protocol's 0.5 Hz frequency for both coordinates.
- Proper 2D rigid registration removes best-fitting translation and rotation,
  without removing scale or shear. Both total and tissue-relative responses
  are analyzed. This does not distinguish camera motion from tissue motion.
- HDBSCAN uses `[cos_x, cos_y, sin_x, sin_y]` in pixel units, with one common
  scaling factor, `min_cluster_size=100`, `min_samples=20`, and a single cluster
  allowed. Absolute position is excluded. Parameter, confidence, 16-pixel-grid
  and block-omission checks are reported for both response representations.
- The spectral graph connects up to 24 initial spatial neighbors within 32
  pixels. Reciprocal local-affine prediction residuals of the harmonic
  coefficient field, plus gradient disagreement, define motion incompatibility.
  This accommodates locally affine rotation/shear. It is a custom efficient
  graph, not a reproduction of a published higher-order hypergraph method.
- Gaussian motion affinities use a 3.75-pixel regularization floor (one model
  pixel), not an estimated noise SD. Checks halve/double the bandwidth, remove
  that floor, change neighbor count, thin the grid, tighten confidence, omit
  blocks, permute motion features, and remove motion information entirely.
- Candidate K ranges from 2 to 8. Selection maximizes the log eigengap-ratio
  excess over geometry, subject to groups containing at least 1%/50 points.
  This chooses a display partition; it does not test whether discrete groups
  exist. Block diagnostics hold the selected K fixed and are not independent
  validation of K selection. Group-affine prediction is compared with an
  equally sized geometry partition and a global affine response.

The complete numerical analysis took **about 17 seconds on four CPU
threads**, including controls. Its 120,087-edge sparse graph uses **2.79 MiB**
of CSR storage, not the program's total memory. No dense point-pair matrix,
GPU inference, or C++ conversion rerun is required. Plotting and video encoding
are separate. Overlays use vectorized point rasterization and bounded streaming
into FFmpeg, avoiding a Python loop over individual points.

Artifacts in `output/clustering/0p5_hz/`:

| File | Purpose |
| --- | --- |
| `analysis_report.pdf`, `figures/*.png` | Summary, continuous maps, candidate labels, response distributions and controls |
| `hdbscan.mp4`, `spectral.mp4` | Full-resolution candidate-label overlays with interpretation in the legend |
| `analysis.npz` | Coefficients, rigid transforms, amplitudes/phases, labels, graph edges, eigenvectors and stability |
| `point_groups.csv` | All 9,935 original point IDs and method-specific labels for later biological comparison |
| `summary.json` | Settings, all control results, input/code hashes, versions and timing |
| `rendering.json`, `verification.json` | Video provenance, decoded counts/rates and numerical/file integrity checks |

Labels are `-2` for insufficient tracking/spatial support, `-1` for HDBSCAN
unassigned points, and nonnegative for method-specific groups. In `analysis.npz`,
full-length label arrays join to `point_id`; fitted arrays and HDBSCAN membership
strengths join to `selected_point_id`; spectral embeddings/stability join to
`spectral_point_id`. Membership strengths are not biological probabilities.
Phase maps use the common raw-motion axis and phase, not a recorded actuator
phase. Total-motion phases have 5th/95th percentiles of -3.03/+3.58 degrees.
Subtracting common motion can create a 180-degree relative-phase flip for points
moving less than the common response; that is not evidence of opposite-phase
cells. Gray phase points fail a heuristic amplitude-to-residual gate. Plotted
interquartile response bands describe points, not confidence intervals.

```sh
.venv/bin/python -m pip install -r requirements-analysis.txt
make test-analysis
# Choose a fresh directory to reproduce; the analysis refuses overwrite.
.venv/bin/python scripts/kinematic_analysis.py output/tracking/0p5_hz output/clustering/new_0p5_hz
.venv/bin/python scripts/present_kinematics.py plots output/clustering/new_0p5_hz
.venv/bin/python scripts/present_kinematics.py render output/clustering/new_0p5_hz
.venv/bin/python scripts/verify_kinematics.py output/clustering/new_0p5_hz
```

Nine synthetic tests cover irregular-time harmonic recovery, missing data,
outliers, rigid-registration conventions and retention of deformation,
affine-invariant graph affinities, recovery of a known motion boundary,
density-cluster recovery, label permutation, group prediction, zero-motion
controls and rasterization.
The final integrity audit independently checks saved fit statistics, rigid
transforms, IDs, CSV labels, observation timestamps, hashes and decoded videos.

Method references: [HDBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html),
[trajectory motion segmentation](https://lmb.informatik.uni-freiburg.de/people/brox/pub/brox_eccv10.pdf),
[higher-order motion compatibility](https://www.mia.uni-saarland.de/ochs/ochs_cvpr2012.pdf),
[sparse eigensolver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.eigsh.html).

## Six continuous motion-feature analyses (0.5 Hz only)

`scripts/motion_features.py` reuses the validated tracking and prior rigid
registration to extract all six requested feature families. It reads the same
9,736 eligible trajectories at 64 acquired timestamps. No TAP inference, video
rendering, cell segmentation, or clustering is repeated. The C++ pipeline and
existing videos, tracks, and clustering outputs remain unchanged.

The output is `output/features/0p5_hz/`:

| File | Contents |
| --- | --- |
| `feature_report.pdf`, `figures/01_*.png` through `08_*.png` | Results, continuous maps, scale/reference controls, prediction checks, and full methods |
| `REPORT.txt`, `methods.json` | Readable findings and exact definitions, gates, assumptions, references, limitations |
| `features.npz` | Per-point features, time-resolved deformation tensors, cycle-return vectors, harmonic fits, controls |
| `point_features.csv` | All original 9,935 point IDs; 199 excluded rows have empty feature fields |
| `distance_curves.csv` | Binned response similarity versus distance, with shuffled-response controls |
| `summary.json`, `presentation.json`, `verification.json` | Numerical summaries, provenance, settings, plot limits, artifact hashes, independent audit |

**Deformation and non-affinity.** Fixed neighborhoods use actual first-frame
tracked positions, with radii 32, 64, and 96 original pixels. The primary radius
is 64 pixels. Every neighbor within the radius is included except the center;
Gaussian spatial weights have sigma=radius/2 and are multiplied by the
neighbor's confidence at the reference and current time. Center-relative
weighted least squares fits `d_ij(t) = F_i(t) d_ij(0)`. There is no local robust
reweighting. At each time, the center must be visible, effective neighbor count
must be at least 12, the spatial Gram condition must be <=25, and det(F)>0.
Scalar descriptors require valid local fits at >=90% of acquired times.

Green-Lagrange strain is `E=(F.T F-I)/2`; area change is det(F)-1, and rotation
is the angle of the proper polar factor. Robust first-harmonic fits of the
strain tensor use Frobenius-isometric packing `[Exx,Eyy,sqrt(2)*Exy]`. Reported
cyclic strain is the RMS Frobenius norm of the fitted oscillatory tensor, not
one axial strain. Principal cyclic extrema exclude the offset and drift;
compression and extension extrema therefore mirror by construction for a
single harmonic. Extension axes require sufficient signal and principal
eigenvalue separation; isotropic or weak deformation has no assigned axis.
Non-affinity is sqrt(weighted temporal mean D2min), where D2min is the weighted
mean squared residual of the local affine fit, in original pixels squared.

**Cycle reversibility.** Compare observed tissue-relative positions at t and
t+2 seconds using acquisition times. The endpoint is bracketed by acquired
samples, with no extrapolation. Save both the uncorrected return and a version
corrected for the estimated first-harmonic interpolation bias; retain linear
drift. Overlapping intervals are not independent cycles. Also compute
neighbor-configuration return, interval strain, and interval D2min using
interval-start relative coordinates and the same initial neighbor membership.
These neighborhood measures use uncorrected interpolated endpoints.

**Coordination and direction.** Local normalized four-coefficient response
similarity and circular phase statistics use signal-qualified neighbors.
Distance curves use at most 600,000 sampled pairs, deduplicated, with shuffled
controls; no forced correlation-length fit is applied. Raw and tissue-relative
responses use different signal masks. Ellipse major/minor amplitudes, ratio,
and axis follow from SVD of the existing cosine/sine coefficient matrix. Weak
or nearly circular trajectories have no assigned axis. Angles are modulo180
degrees, clockwise from image-right because image y increases downward.

**Waveform and cycle variability.** Fit intercept, linear trend, and sine/cosine
terms at 0.5 and 1 Hz, using confidence-weighted radial Huber IRLS. Compare one
and two harmonics by predicting each of four omitted two-second blocks; retain
the partial fifth block in training. Separately fit each complete cycle with
both harmonics and compute first-harmonic RMS-amplitude CV and projected-phase
circular SD. Including the second harmonic prevents a known source of false
cycle variability from an omitted periodic component. First-harmonic-only cycle
fits are retained as sensitivity controls. Signal gates are heuristic, not
significance tests or confidence intervals.

Sparse moment operators process all observation times without a dense N-by-N
matrix. Controls include three radii, complementary checkerboard neighbor
subsets, confidence>=0.8, omitted cycles, raw/rigid-frame invariance, and
shuffled-response distance curves. The numerical run takes about 25 seconds on
four CPU threads; compression and figures are additional. An additional affine
fit with free neighborhood translation checks dependence on central-tracer
motion, particularly at asymmetric boundary neighborhoods. Its residual is a
patch-fit residual, distinct from classic center-relative D2min. Dense point coverage
does not imply equally fine independent spatial resolution.

```sh
make test-features
# A new output path is required; prior outputs are preserved.
.venv/bin/python scripts/motion_features.py output/clustering/0p5_hz output/features/new_0p5_hz
.venv/bin/python scripts/present_motion_features.py output/features/new_0p5_hz
.venv/bin/python scripts/verify_motion_features.py output/features/new_0p5_hz
```

Thirteen synthetic tests cover affine stretch/shear, rigid rotation, singular and
missing support, independent direct affine fitting, exact-lag interpolation and
drift, cycle configuration, harmonics and omitted-cycle prediction, waveform
omission bias, ellipse/isotropic-axis masking, circular phase wrap, and the
actual half-pixel seed-grid checkerboard split and corrupted boundary centers. The separate real-data audit
uses direct weighted least squares and scalar IRLS to check saved calculations,
as well as IDs, CSV joins, timestamps, summary statistics, and source hashes.

These are **image-tracer kinematics**, not identified cells, verified cell
rearrangements, 3D volume change, stiffness, viscosity, force, or energy
dissipation. Non-affinity can include smooth deformation curvature, out-of-plane
motion, and tracking error. Harmonics can originate in the forcing or imaging
pipeline. The prior reverse-track audit is not a calibrated noise model; four
cycles and thousands of correlated tracers are not independent biological
replicates. Full limitations and primary method references are in the report.

## Independent cell/nucleus correspondence (0.5 Hz)

The user identifies green/Cam1 as membranes and red/Cam2 as nuclei inside the
tissue (red objects outside can be fluorescent beads). `cell_segmentation.py`
uses original, separate raw16 planes: nuclear detection and distance watershed
seed a green membrane watershed. It never reads motion features. Reject
ambiguous/edge/artifact cells using image evidence and require stable cell
outlines and nuclear identities across nuclear thresholds ±15% and full versus
half resolution. Ten acquired snapshots are segmented independently; cell IDs
are local to each snapshot, not tracked identities. Automatic masks have no
expert-annotated accuracy estimate.

`cell_correspondence.py` joins actual predicted positions, using TAP's half-pixel
raster convention, to accepted masks. Same-anchor within/across comparisons
match distance, axial direction, tissue-edge distance, both channels' local
intensity/texture, confidence and visibility. Cell pairs use 12–64px separation;
smaller nuclear pairs use 6–32px and remain inside the same parent cell. Guards
exclude uncertain boundary assignments (4px primary, 2/8px sensitivity).
Compare four harmonic xy coefficients before/after a broad label-free spatial
B-spline fit. Independently match boundary-near/far points within each cell for
cyclic strain and local response-gradient enrichment. `adjust_cell_correspondence.py`
adds paired regression for residual image/position/quality imbalance.

Equal-cell averages and 128/256px spatial-block resampling avoid treating all
tracers as independent. These conditional intervals do not quantify tracking or
segmentation error or biological variability. Snapshot memberships and omitted
cycle fits are sensitivity checks on one record. The masks are 2D sections;
there is no force, stiffness, causal network or validated cell-type inference.

The C++ reader's `--plane-index` exports validated offsets and metadata for the
whole source CZI without rendering or copying image planes. Python memory-maps
these offsets read-only. Segmentation uses compiled OpenCV/SciPy/scikit-image
kernels; matching uses capped KD-tree neighborhoods and the smooth field has
16 basis entries per point. No TAP inference is repeated and previous results
are preserved. Main processing takes about 40s on four CPU threads, adjustment
about 5s, and report rendering/verification about 5s combined on this machine.

```sh
rtk proxy .venv/bin/python -m pip install -r requirements-analysis.txt
rtk proxy make all test test-cells
# Both the index path and output directory must be new.
rtk proxy build/czi-video sine_frequency_sweep_somites_PSM.czi --plane-index /tmp/new_cell_index.json
rtk proxy .venv/bin/python scripts/cell_correspondence.py /tmp/new_cell_index.json output/cell_correspondence/new_0p5_hz
rtk proxy .venv/bin/python scripts/adjust_cell_correspondence.py output/cell_correspondence/new_0p5_hz
rtk proxy .venv/bin/python scripts/present_cell_correspondence.py output/cell_correspondence/new_0p5_hz
rtk proxy .venv/bin/python scripts/verify_cell_correspondence.py output/cell_correspondence/new_0p5_hz
```

The completed run is in `output/cell_correspondence/0p5_hz/`: PDF/plain-text
report, masks and overlays, all point assignments and candidate-cell quality
scores, exact matched comparisons, complete effect summaries and provenance
audit. First-frame segmentation retains 139 stable cells containing 5,172 of
9,736 eligible tracers. The main cell comparison uses 596 matched anchors across
123 cells; after broad-field removal its across-minus-within mismatch is
−0.0304px (−1.93%; conditional 95% block interval −0.1204 to 0.0623px).
It does not establish within-cell similarity beyond proximity/appearance.
Adjusted primary boundary tests do not establish positive enrichment. Nuclear
similarity is under-supported (six main comparisons; none with strict image
matching), so it is inconclusive. These findings do not exclude spatially
varying tissue response or true cell-scale mechanics below the present method's
resolving ability. See the report for sensitivity-dependent exploratory results.

Eleven synthetic tests cover image segmentation, raster coordinates, overlap
ambiguity, matching constraints, known response/null cases, sparse affine-field
removal, equal-cell aggregation and covariate adjustment. The independent audit
checks 97,360 point/image joins, all saved matching calipers, 296 direct and 170
adjusted effects, and input/code/artifact hashes. The C++ suite includes exact
raw16 plane-offset export and overwrite protection.

## Spatial point crowding (0.5 Hz)

`rtk proxy .venv/bin/python scripts/spatial_crowding.py` audits saved acquired-frame
coordinates without rerunning inference; it requires a fresh `output/crowding/0p5_hz/`.
It measures nearest, eighth and 32nd neighbor spacing, close-point fractions,
fixed initial grid-edge contraction and existing coarse affine area change.
A constant always-visible cohort controls visibility changes. Results include
CSV/NPZ data, a figure/PDF, provenance and 1,024 independent brute-force neighbor
checks. Processing takes a few seconds.

At 2.027s, median nearest spacing falls from 7.65 to 4.70px and the fraction
within 4px of another point rises from 4.08% to 31.81%. The median 32nd-neighbor
distance changes much less (25.34 to 24.11px). This establishes crowding in the
predicted cloud, not biological clustering: the initial samples were a regular
grid, and tracking irregularity can shorten nearest distances without bulk
compression. Earlier motion-response clustering tested a different question.

An exploratory Fourier diagnostic finds a strong 60px repeating pattern in
both image axes near the crowding maximum, consistent in scale with the model's
initial 32x32 feature grid over the 1920x1920 source. The coordinate-phase
distribution also concentrates near the corresponding grid-cell centers.
This raises a specific concern about tracking-grid bias; it does not establish
causation. A translated-image control, with unchanged physical query points
mapped back into the original frame, is the next discriminating check before
interpreting the clumps or fine-scale mechanics biologically. All diagnostic
periods (8/15/30/60/120px) are retained; no clustering significance is claimed.

## Native 512px crop benchmark (0.5 Hz)

The screenshot's marked box covers approximately 910 × 910 original pixels.
The selected **512 × 512 native-pixel** window is centered inside it, at
zero-based source origin **(365, 320)**; exclusive bounds are **(877, 832)**.
See [the locator](output/native_crop/0p5_hz_marked/crop_location.png).
This is a fixed window, with no image resizing, moving crop, or anatomical
claim that it contains exactly one somite. The field spans about 108.2 µm.

`--crop X,Y,W,H` is implemented in the C++ reader before display rendering and
optional box reduction. Only the selected source rows/columns are processed.
For the audit, a 16px context border is retained in a single 544px FFV1 video;
all 379 frames were verified exactly against the CZI LUT and blend formula.
Cropping and full verification took 4.53s. The tracking input is the central
512px square. Quantitative summaries use the 64 original acquisition times.

The benchmark compares BootsTAPIR v2 with initial localization at 512px versus
256px followed by the final 512px refinement. The latter returns only that
finest refinement, without averaging predictions across resolutions. Both use
the same 256 spatially distributed queries, balanced across four phases of a
4px candidate lattice. Seed eligibility uses the original image tissue mask
and a provisional motion/border/coverage guard from the earlier tracks.
This is a selected interior sample, not unbiased coverage of the entire crop.

Controls include a repeated stationary image, known image translations, and
several shifted crop origins with the same physical queries. Shifts use actual
neighboring source pixels; predictions are restored to the common source
coordinates. The 8px and 16px coarse-feature periods are both tested. Real
origin shifts also change edge context, so these are pipeline sensitivity
tests rather than a perfectly isolated intervention on one network layer.

An independent image comparator uses 41/61px RGB templates on the acquired
frames, with fixed smoothing, ambiguity, reverse-closure, texture and cross-window
agreement gates. Search hints come from the prior image-only regional audit;
TAP coordinates never initialize or qualify these matches. It accepts 26.7%
of noninitial observations. It measures local image correspondence, not
verified biological material trajectories. This comparator differs from the
earlier green-channel Lucas–Kanade check; their coverage is not comparable.

The 256px-initialized native-crop candidate retains 99.47% of acquired audit
observations, compared with 73.46% for 512px initialization. Independent image
displacement disagreement is about 1.22px median for the former, but origin
sensitivity remains: a (+8,+8)px shift produces 1.43px median disagreement.
All-point tails, rejected observations, matched support and detailed controls
are retained in [the report](output/native_crop/0p5_hz_marked/REPORT.txt) and
`summary.json`. The crop improves the tested pipeline; it does not establish
cell identities or validate fine-scale strain, crowding or mechanical groups.

The experimental preview uses 1,180 exact legacy 8px seeds inside the guarded
region. Colors encode initial position, not cell membership. Only currently
visible predictions are drawn; no missing trajectories are filled. Full-frame
production videos, tracks and previous analyses remain unchanged.

```sh
rtk proxy make test test-native-crop
# Preparation requires a new directory; inference resumes only identical inputs.
rtk proxy .venv/bin/python scripts/prepare_native_crop.py
rtk proxy .venv/bin/python scripts/track_native_crop.py --phase audit
rtk proxy .venv/bin/python scripts/check_native_image_motion.py
rtk proxy .venv/bin/python scripts/benchmark_native_settings.py --cases all
rtk proxy .venv/bin/python scripts/analyze_native_crop.py
rtk proxy .venv/bin/python scripts/benchmark_native_settings.py --phase dense
rtk proxy .venv/bin/python scripts/render_native_crop.py
rtk proxy .venv/bin/python scripts/verify_native_crop.py
```

The GPU runners require Metal access. Features are cached once per resolution
and input condition; queries use 16-point batches, and only the temporally
independent initialization cost volume uses 16-frame batches. The full video
remains together for temporal refinement. Bounded initialization is compared
directly with the original implementation. Input/output hashes, original
point IDs, source-coordinate restoration and confidence masks are verified.
The 1,180-point run took 141.8s and retains 99.50% of acquired observations;
its 64 shared audit trajectories reproduce exactly. The final verifier passes
90 scalar distribution checks in addition to the 85 analysis invariants.
`make test-native-crop` checks real-context shift geometry, positive half-up
display rounding and independent subpixel correspondence on known motion.

## Full visible tissue and mechanics in the native crop (0.5 Hz)

The newer [full-tissue preview](output/native_crop/0p5_hz_full_tissue/tracked_full_tissue.mp4)
keeps the original source ROI, x=[365,877), y=[320,832), and samples its complete
green-fluorescence tissue outline. **2,892 seeds** start inside the displayed
field, compared with 1,180 in the earlier central-patch experiment. There are
**4,375 unique source-lattice seeds** including a 96px halo for entering tissue.
No old-track coverage filter or central-square exclusion selects these points.
The 8px sampling lattice and an 8px boundary allowance are explicit; this is
not individual-cell segmentation or literal tracking of every image pixel.

A separate [points-only video](output/native_crop/0p5_hz_full_tissue/tracked_full_tissue_points_only.mp4)
shows the same point identities, colors, visibility gates and 379-frame timing
on a solid black **512×512** field, without microscopy, heatmaps or text.
The original video is unchanged. Generate it with
`rtk proxy .venv/bin/python scripts/render_points_only.py` (`--replace` to overwrite
that derivative). Its JSON records input/output hashes and verifies that all
64 acquired-frame point counts match the original preview.

Four overlapping native **512px inference windows** have 256px cores. Real
surrounding source pixels provide context for the entire display field.
Duplicate queries in the overlaps test sensitivity to window context and let
each local affine neighborhood use predictions from a single window. Point
identities are never switched between windows during playback. The C++ reader
renders one **800px lossless context** clip; all 379 frames match the original
CZI display/interpolation formula exactly. The viewing derivative retains the
512px image and appends a 56px footer so captions cover no tissue.

The 256-query pilot compares inference on 64 acquired frames with inference
on 379 interpolated inputs, using identical physical queries and windows.
Acquired input retains **97.90%** of acquired audit observations versus
**94.72%** with interpolated input, with similar independent image-comparison
errors (1.260 vs 1.284px median) and about 4.7× shorter pilot runtime.
The expanded run therefore uses **acquired frames**. Intermediate video
positions are explicitly labeled linear display interpolation; both endpoint
observations must pass confidence and tracking-window edge gates.

Across acquired frames, at least **99.63%** of a 4px sample of the independently
segmented tissue is within 12px of a displayed point; the mean is 99.95%.
The minimum for the 32px display-border band is 99.23%. This demonstrates
spatial coverage, not biological tracking accuracy. Point visibility and
coverage gaps are retained per frame rather than silently filled.

The dense controls include both signs of the 8px origin shift, stationary
images, known translations, and a known small stretch/shear deformation.
Local affine fits with free translation use 32/48/64px radii, corresponding to
13.5/20.3/27.0µm gauge diameters. They estimate objective Green strain,
projected area change, polar rotation and a patch-fit non-affine residual.
Harmonic fits use original timestamps, a 0.5Hz response, intercept and drift.

Reliability combines geometric/visibility support, origin sensitivity,
synthetic-control error, duplicate-window differences and a stricter confidence
gate. A response must exceed twice the operational sensitivity floor; this
floor is not a statistical confidence bound. Passing the complete control set
also requires a separate-window context check; estimates where that comparison
is unavailable remain explicitly provisional. Omitted-cycle fits assess
repeatability, and spatial contrast is measured relative to a whole-ROI
affine response. The maps retain unsupported regions explicitly. Different
window sizes measure different spatial averages. No stress, modulus,
viscosity, force phase or biological cell identity is inferred.

All outputs and qualifications are in the [report](output/native_crop/0p5_hz_full_tissue/REPORT.txt).
Supplemental figures show [rotation and non-affine residuals](output/native_crop/0p5_hz_full_tissue/mechanics/rotation_and_nonaffine.png),
[area response and phase](output/native_crop/0p5_hz_full_tissue/mechanics/area_response.png),
and [directional strain components](output/native_crop/0p5_hz_full_tissue/mechanics/strain_components.png).
Each also has a PDF. Rotation and residual maps are descriptive: the strain
acceptance criteria do not validate those features. Area phase retains its
separate saved acceptance mask. See [figure notes](output/native_crop/0p5_hz_full_tissue/mechanics/SUPPLEMENTAL_FIGURES.txt).
These plots reuse the saved arrays without tracking or mechanics refitting.
The previous central-crop benchmark and full-frame production results remain
available. Source-coordinate IDs, overlap membership, image masks, control
trajectories and exact hashes are retained for review.

```sh
rtk proxy make test-full-tissue test-features
# Preparation requires a new root; identical inference runs resume safely.
rtk proxy .venv/bin/python scripts/track_full_tissue.py --phase prepare
rtk proxy .venv/bin/python scripts/track_full_tissue.py --phase audit --sampling acquired
rtk proxy .venv/bin/python scripts/track_full_tissue.py --phase audit --sampling interpolated
rtk proxy .venv/bin/python scripts/check_full_tissue.py
rtk proxy .venv/bin/python scripts/check_full_tissue.py --compare
rtk proxy .venv/bin/python scripts/track_full_tissue.py --phase dense --sampling acquired \
  --cases baseline,plus8,minus8,frozen,translation,affine
rtk proxy .venv/bin/python scripts/render_full_tissue.py
rtk proxy .venv/bin/python scripts/full_tissue_mechanics.py
rtk proxy .venv/bin/python scripts/present_full_tissue.py
rtk proxy .venv/bin/python scripts/verify_full_tissue.py
rtk proxy .venv/bin/python scripts/plot_full_tissue_components.py
```

## Native-crop mechanics heatmap videos

Twelve videos and matching previews are in
`output/native_crop/0p5_hz_full_tissue/mechanics/mechanics_videos/`.
`README.txt` in that folder describes every quantity and its interpretation.

| Video | Displayed quantity |
| --- | --- |
| `01_strain_magnitude.mp4` | Time-varying Green strain magnitude |
| `02_strain_components.mp4` | Time-varying Exx, Eyy and tensor shear Exy |
| `03_principal_strains.mp4` | Time-varying maximum/minimum principal Green strains |
| `04_projected_area.mp4` | Time-varying projected area change relative to frame zero |
| `05_rotation.mp4` | Time-varying polar rotation; positive clockwise in image coordinates |
| `06_nonaffine_residual.mp4` | Time-varying residual RMS at the saved affine fit |
| `07_cycle_response_and_reliability.mp4` | Strain harmonic RMS, available-control floor and unchanged reliability classes |
| `08_strain_scale_comparison.mp4` | All fitted strain responses at 13.5/20.3/27.0 µm diameters, with qualification marks |
| `09_rotation_amplitude_scales.mp4` | Rotation oscillation amplitude at those three scales |
| `10_nonaffine_rms_scales.mp4` | Recording-wide non-affine RMS at those three scales |
| `11_area_response_summary.mp4` | Area amplitude, available-control floor, qualification marks and exploratory fitted relative phase |
| `12_strain_response_summary.mp4` | Strain-component amplitudes, principal extrema and exploratory fitted reference extension axis |

Videos **01–06 change with time**. Videos **07–12 move the existing full-record
summary values with their tracked samples**; their amplitudes/phases are not new
framewise measurements. Every image panel retains the native 512×512 field,
with its legends outside the crop. The primary gauge diameter is 20.3 µm.

The 379-frame displays reuse the existing C++ blended video and its timing;
only 64 acquired observations underpin the fields. Between observations, point
positions and saved deformation gradients are interpolated for display, and
strain/area/rotation are derived consistently from that gradient. Residual RMS
is interpolated directly. Both endpoints must be valid. Frames are explicitly
labeled as acquired or display interpolation.

The regenerated overlays use **45% color / 55% background**. Instantaneous maps
use all saved, locally valid tissue fits, retaining tracking-confidence, image-edge,
neighbor-count, conditioning and positive-Jacobian gates. Whole-record/control
acceptance is displayed separately rather than removing locally valid samples.
Full-record maps use all finite saved summaries. This broadens the descriptive
view without changing the original analyses or promoting estimates to validated
results. Grey dots mark visible tracks with no usable value, or estimates lacking
the qualification specified by the panel.

Heatmaps copy the exact scalar from the nearest **valid source for each field**,
within **12 native pixels (2.54 µm)**, on a 2px display raster. They are expanded to
native pixels and clipped to the tissue mask. An unavailable center no longer
blocks a nearby valid source. This bounded spatial display interpolation does
not create point trajectories, average values, or establish 2px mechanical
resolution. Areas without a valid source within the bound remain uncolored;
literal gap-free measurements cannot be guaranteed from the saved data.
Signed-distance interpolation supplies intermediate tissue silhouettes; acquired
masks remain exact. Previous fixed color scales are retained for comparison
(originally pooled 99th-percentile limits), with explicit saturation labels and
counts; cyclic phase/direction use full ranges.
`manifest.json` and `frame_statistics.csv` preserve limits, extrema, coverage and
saturation counts. Uncolored gaps mean unavailable values, not zero deformation;
inference-window/control geometry can contribute to their shape.

Previously masked phase/direction estimates are derived from existing fitted
coefficients and labeled exploratory; the originally qualified values agree
exactly. Zero-amplitude phases and degenerate axes remain undefined. Additional
defined angles may still be unstable or noise-dominated. Original qualification
masks remain unchanged and are shown with grey dots. Available-control floors
take the maximum existing component; when checks are missing, these are lower
bounds on uncertainty, not evidence that the missing checks passed.

Rotation includes bulk motion and is not fluid vorticity. Rotation and non-affine
residuals remain descriptive without feature-specific validation. A passed
cycle-response test does not validate every instantaneous component. These are
overlays of existing 2D image kinematics, not new cell stiffness/stress estimates.

```sh
rtk proxy make test-mechanics-videos
rtk proxy .venv/bin/python scripts/render_mechanics_videos.py
rtk proxy .venv/bin/python scripts/verify_mechanics_videos.py
```

The renderer requires `--replace` to regenerate a completed video set. It reuses
the saved tracking, deformation fits and C++ context video. Sparse residual
evaluation at saved fits matches their original time-RMS summaries and passes
48 independent direct neighborhood checks. One RAM cache shares decoded frames
and spatial lookups; at most three single-thread encoders run simultaneously.
No GPU inference or mechanics refit is required. Ten tests cover physical
identities, display interpolation, residuals, bounded valid-source lookup,
undefined angles, missing controls and opacity. Verification independently
checks all locally valid strain observations, 11,749 panel/frame records and
2,000 preview pixels (including qualification marks), plus source/output hashes
and video frame counts/timing. The manifest records render time and previous/new
tissue coverage for each panel; `verification.json` records actual check counts.

The denser overlays retain their source coverage at the updated opacity. Instantaneous
strain/rotation/area/residual overlays cover **99.94% of the tissue mask on
average** (minimum 99.55% over display frames), versus 81.06% previously.
Full-record fitted summaries average 99.62% coverage. These are display-coverage
fractions, not independently measured area or control-qualified fractions.
Verification passed for all 12 movies, 259,915 locally valid strain observations,
48 direct residual calculations, all panel/frame records and both pixel audits.

## Native-crop neighbor phase video

The [three-panel phase video](output/native_crop/0p5_hz_full_tissue/mechanics/neighbor_phase/neighbor_phase_heatmaps.mp4)
and [report](output/native_crop/0p5_hz_full_tissue/mechanics/neighbor_phase/README.txt)
compare signed point-motion oscillations at 0.5 Hz. The panels show point phase
relative to nearby points, agreement with those neighbors, and phase relative
to a fixed crop-wide mean-motion reference. The overlay retains 45% opacity.

Every trajectory is projected onto one fixed common oscillation axis, 44.665°
clockwise from image x. Fits use intercept, drift, cosine and sine on the **64
acquired observations**. Phase does not come from speed or strain magnitude.
The primary neighborhood is a fixed initial radius of **32px / 6.762µm**,
excluding the center itself. Its reference is a Gaussian-distance-weighted
circular mean of tested neighbor phases, requiring at least six neighbors and
a resultant magnitude of at least 0.5. Additional 16/48px neighborhoods test
scale sensitivity. Positive point-minus-reference phase means a later peak;
90° corresponds to 0.5s, modulo the 2s cycle. Exactly ±180° has ambiguous lead/lag.

The agreement score is mean cosine of pairwise phase difference: +1 in phase,
−1 anti-phase, and 0 for quarter-cycle or mixed phases. It is not spectral
coherence or a measure of causal coupling. The reference for the third panel
is the fixed 2,566-point cohort's mean motion, not force or area change. Camera
and actuator recordings are not yet synchronized.

There are **2,480 tested points** with a local reference at the primary radius.
Their median absolute local phase difference is **0.242°**, the 95th percentile
is **0.720°**, and the median sensitivity envelope is **2.840°**. None exceed
both the conservative envelope and the direct perturbation sensitivity;
the same conclusion holds at 16/48px. All 52,915 retained neighbor pairs differ
by less than 10°. These data show near-in-phase projected motion; they do not
resolve local propagation delays above the specified tracking sensitivity.
The sensitivity envelope is an operational check, not a confidence interval.

For a denser descriptive video, **3,011 identifiable center fits** with usable
neighbor references are displayed, with incomplete support marked in gray.
These additional centers never enter the tested neighbor reference or the
reported tested-subset conclusions. Missing/weak phases and undersampled or
canceling references remain unavailable. Colors are fixed full-record values
moving with the tissue; interpolated video frames add no observations. Shared
forcing, response geometry and correlated tracking errors can affect phase;
no cell coupling, force lag or viscoelastic modulus is inferred.

The [diagnostic figure](output/native_crop/0p5_hz_full_tissue/mechanics/neighbor_phase/phase_diagnostics.png)
shows the reference motion, a magnified phase distribution, and phase versus
sensitivity. The folder also contains point/pair arrays, a CSV, source hashes,
and independent verification. Sparse neighborhood graphs avoid all-pairs work;
analysis uses existing tracks and takes about 3 seconds, with no inference rerun.

```sh
rtk proxy make test-neighbor-phase
rtk proxy .venv/bin/python scripts/analyze_neighbor_phase.py
rtk proxy .venv/bin/python scripts/render_neighbor_phase.py
rtk proxy .venv/bin/python scripts/present_neighbor_phase.py
rtk proxy .venv/bin/python scripts/verify_neighbor_phase.py
```

The analysis/renderer require `--replace` to overwrite their completed outputs.
Seven synthetic tests check lag sign, drift, irregular sampling, angular wrap,
anti-phase behavior, cancellation, weak signals and descriptive/reference
separation. Artifact verification checks 300 direct neighborhood calculations,
52,915 pairs, 3,000 preview pixels and all 379 video frames' metadata/timing.

## Per-track PCA, phase and proximity clusters

The [cluster video](output/native_crop/0p5_hz_full_tissue/motion_clusters/tracked_full_tissue_clusters.mp4)
shows fixed cluster identities as colored points on black, with the original
512×512 field, 379-frame timing and visibility. Gray points are unassigned,
not one shared cluster. The [report](output/native_crop/0p5_hz_full_tissue/motion_clusters/REPORT.txt)
and [diagnostic comparison](output/native_crop/0p5_hz_full_tissue/motion_clusters/cluster_diagnostics.png)
describe the features, controls and limitations.

A [tissue-background version](output/native_crop/0p5_hz_full_tissue/motion_clusters/tracked_full_tissue_clusters_on_tissue.mp4)
places those same colored/gray points over the original native zebrafish images.
It reuses the saved cluster identities and palette, with matching timing and
point counts in every frame; the black-background version remains unchanged.
Generate it with `rtk proxy .venv/bin/python scripts/render_cluster_overlay.py`
(`--replace` to overwrite that derivative). Its manifest records source hashes,
all-frame count agreement and an exact preview-pixel check against the source.

Each track gets its own mean-centered 2D PCA using acquired observations.
Phase is fitted at 0.5 Hz along that track's own principal axis, with an
intercept and linear trend. Pair comparisons handle the joint PCA-axis/score
sign ambiguity, preventing false 180° phase flips. PCA retains drift and common
motion; no bulk subtraction or interpolated observations enter the features.

Sparse complete-linkage clustering requires **every within-cluster pair** to
have separation ≤12µm, axial difference ≤10°, and circular phase difference
≤10°. Separation is bounded both initially and at every jointly visible
acquired time. Each group must also be connected through initial contacts
≤3.5µm, so long chains cannot join distant matching points. Minimum group size
is four. The 12µm diameter is a provisional working scale, informed only by the
11.06µm median equivalent diameter of earlier cell candidates; no cell labels
or boundaries determine membership. Additional 8/16µm runs test size sensitivity.

Of 4,375 tracks, 4,012 have identifiable baseline features and **3,111 tissue
tracks** pass the feature/stability gates. The result contains **190 clusters**,
with **158 entering the crop** and 2,476 colored points appearing there during
the recording. Median cluster size is 16 points. The maximum observed diameter
is **11.983µm**. Original displayed points remain present; unstable, exterior
and undersized-group points are gray.

Removing phase leaves the primary partition identical (**ARI 1.000**).
Direction and proximity drive this result: proximity alone gives ARI **0.595**.
Alternative ±8px tracking origins give ARI **0.645/0.652**, so some boundaries
are sensitive to tracking context. These are exploratory local motion groups,
not recovered cells or demonstrated discrete mechanical units. Parameter,
feature-ablation, paired-shuffle and tracking-perturbation comparisons are saved.

The complete analysis and controls took about **9 seconds**; primary clustering
took **0.39 seconds**. It reuses the existing C++/TAP outputs and sparse local
pairs, without a dense all-pairs temporal array or any tracking rerun.

```sh
rtk proxy make test-motion-clusters
rtk proxy .venv/bin/python scripts/cluster_native_motion.py
rtk proxy .venv/bin/python scripts/render_motion_clusters.py
rtk proxy .venv/bin/python scripts/present_motion_clusters.py
rtk proxy .venv/bin/python scripts/verify_motion_clusters.py
```

Analysis/rendering require `--replace` to overwrite their derived outputs.
Nine synthetic tests cover PCA/phase identities, sign flips, isotropic motion,
hard diameter/connectivity limits, anti-phase exclusion and agreement with
independent SciPy complete linkage. Verification independently checks real-track
PCA via SVD, every cluster's pairwise spatial/motion limits and connectivity,
unique colors, preview pixels and all 379 frame counts against the source.

## Boundary-driven FEM pilot in the native 0.5 Hz crop

The [FEM results folder](output/native_crop/0p5_hz_full_tissue/fem/)
contains a [three-panel video](output/native_crop/0p5_hz_full_tissue/fem/fem_analysis.mp4),
[validation figures](output/native_crop/0p5_hz_full_tissue/fem/fem_validation.png),
[model comparison](output/native_crop/0p5_hz_full_tissue/fem/material_model_comparison.png),
and a [complete report](output/native_crop/0p5_hz_full_tissue/fem/REPORT.txt).
The movie shows measured track displacements, uniform-FEM predicted deformation,
and error at withheld interior points. All three columns show the same time.
Each tissue panel retains native 512px scale. Only the 64 acquired times are
solved; the 379-frame viewing video labels intermediate display interpolation.

The primary model uses **508 nodes and 799 P1 triangles**, with measured
displacements prescribed on the full boundary of the initial tissue patch.
Boundary observations and **1,567 interior validation locations** use disjoint
point IDs, separated by a spatial guard band. Whole-patch rigid motion is fitted
using boundary observations only. Displacements are anchored to query locations
at the first acquired frame. Entering material outside the initial patch is not
silently incorporated into this fixed material mesh.

Uniform plane-stress elasticity gives **1.005 µm interior RMS error**. Mesh,
boundary-interpolation, tracking-origin, alternate-window and 2D constitutive
assumptions are tested. A finite-deformation St Venant–Kirchhoff check gives
**1.018 µm RMS**. A four-band model reduces joint spatial/cycle holdout errors
by **8.7–11.1%**, but its relative stiffness contrasts depend on regularization
and parameter bounds. This is an exploratory predictive comparison, not a
validated biological stiffness map. A narrower boundary band and stricter
confidence scenario lack sufficient boundary support and are recorded as
unavailable rather than passed checks.

The solver uses vectorized element assembly and compiled SciPy/SuperLU sparse
factorizations reused across frames; the final analysis, controls and model
comparisons took **12.3 seconds** on four CPU threads. It requires no additional
GPU tracking or package installation. The C++ image pipeline is unchanged.
No physical stress, absolute modulus, viscosity or force-phase estimate is made.

```sh
rtk proxy make test-fem
rtk proxy .venv/bin/python scripts/analyze_fem.py
rtk proxy .venv/bin/python scripts/render_fem.py
rtk proxy .venv/bin/python scripts/verify_fem.py
```

The analysis refuses to overwrite a completed result without `--recompute`.
`model.npz` and `point_validation.csv` retain predictions, observed positions,
geometry, point roles, masks and control scales. Hashes pin the inputs and
artifacts. Verification independently assembles the elasticity problem,
checks boundary interpolation by QR, reconstructs the held-out scores, and
checks Green strain from direct triangle maps and the rendered video timing.

## Native-crop cell segmentation versus existing tracks

The completed image-only cell-correspondence analysis is in
`output/native_crop/0p5_hz_full_tissue/cell_correspondence/`. Start with
`cell_track_overlay.mp4`, `01_cell_alignment.png`, `02_identity_retention.png`,
`03_localization.png`, `04_motion_correspondence.png`, and `REPORT.txt`.

All 64 acquired raw16 images are segmented at native resolution using green
membranes and red nuclear seeds, with the existing 800px source context. Nuclear
threshold and resolution controls reject unstable masks. Primary outlines also
require >=70% membrane support and complete coverage within the displayed ROI.
These are conservative, automatically screened cell cross-section candidates;
sections without a detected nucleus can remain unresolved. There is no expert
annotation accuracy estimate. Independent red-image matching and green-outline
agreement establish reference identities without TAP input; uncertain identities
are never counted as point crossings.

The initial cohort contains **766 points in 31 candidate cells**. Across frames
1–63, only **26.97%** of possible point observations have sufficiently supported
cell identities and unambiguous membership. Within that selected subset,
**99.846%** retain their initial cell assignment. This conditional fraction is
not a whole-video tracking accuracy estimate; identity coverage is weakest at
large excursions. All unavailable states are retained and plotted.

Area-normalized point enrichment averages **1.019 near membranes** and
**0.972 inside nuclear masks**, where 1 means area-proportional occupancy.
Initial-lattice and known-motion controls are provided; changing mask coverage
and image texture prevent a mechanical interpretation of these ratios alone.
The primary matched motion comparison uses **113 anchors across 25 cells**:
across-minus-within harmonic mismatch is **-0.0534px RMS**, with a conditional
128px spatial-block interval **[-0.2546, 0.1827]**. Positive would favor within-cell
similarity. Only seven blocks support this descriptive interval; there are too
few 256px blocks for an interval. No consistent extra within-cell similarity is
established. Origin shifts, alternate tracking windows, segmentation/matching
settings, omitted cycles, and ten membership snapshots are retained.

Pairs stay in one tracking window and match separation, direction, tissue
position, image intensity/texture and tracking quality. Broad image-motion
variation is removed before the primary comparison. Primary pairs are selected
from initial image labels, without requiring favorable subsequent retention.
No cell stiffness, stress, viscosity or 3D volume is inferred.

```sh
rtk proxy make test-native-cells
rtk proxy .venv/bin/python scripts/native_cell_images.py
rtk proxy .venv/bin/python scripts/analyze_native_cells.py
rtk proxy .venv/bin/python scripts/present_native_cells.py
rtk proxy .venv/bin/python scripts/verify_native_cells.py
```

Initial preparation and analysis refuse to overwrite completed stages. Explicit
`--reuse-segmentation` rechecks identities using hash-verified cached masks;
`--refresh` recomputes numerical analysis from verified inputs. Presentation
regenerates its own derived artifacts. The overlay contains **64 acquired frames**
at uniform playback spacing, with actual acquisition timestamps printed;
analysis uses exact timestamps. Point colors encode initial cell membership and
remain fixed; gray points were outside the initial accepted-cell cohort.

Existing C++ preparation and TAP results are reused. Raw-plane memory mapping,
compiled image kernels, cached masks, sparse splines and capped KD-tree queries
avoid frame-stack exports, GPU reruns and dense all-point distance matrices.
Numerical analysis took about **9 seconds**, and presentation about **7 seconds**.
Seventeen tests pass. Independent verification reconstructs **840,000**
point/status assignments across three tracking conditions, checks all
**280,000** exported point-frame rows and primary matching constraints, verifies
hashes, and decodes all video frames. These checks establish computational
consistency, not biological ground truth.

## CZI support and data interpretation

The reader supports a single-part, uncompressed, full-resolution Gray16 CZI with
DV directory entries, consistent X/Y, contiguous T, and the same channels at
each time point. Other dimensions must be singletons at zero. Compression,
tiles/mosaics, pyramids, multi-sample subblocks and multipart data are rejected.
This is a narrow reader for the supplied file, not a replacement for libCZI.

Display mapping clips/scales the 16-bit measurements to RGB8 using fixed CZI
brightness/gamma/color settings. Composite channels add with saturation.
FFV1 preserves rendered RGB, not the original 16-bit measurements. H.264 adds
lossy YUV420 chroma subsampling; odd image dimensions are padded on the right
and bottom. Keep the original CZI for quantitative analysis.

Format references:
[ZEISS libCZI structures](https://github.com/ZEISS/libczi/blob/main/Src/libCZI/CziStructs.h),
[ZISRAW specification](https://www.physics.hmc.edu/~gerbode/wp-content/uploads/2012/06/DS_ZISRAW-FileFormat_Rel_ZEN2011.pdf).
Motion-filter reference:
[FFmpeg minterpolate](https://ffmpeg.org/ffmpeg-filters.html#minterpolate).

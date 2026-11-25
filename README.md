# CZI frequency clips and dense point tracking

The active outputs are three independently interpolated frequency clips from
`sine_frequency_sweep_somites_PSM.czi`. Conversion and splitting run entirely in
C++17 and FFmpeg. Python is used only for optional motion auditing, tests, and
the separate BootsTAPIR tracking stage.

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

`make test` runs **16 integration tests** with synthetic CZI fixtures and actual
FFmpeg encoding/decoding. They cover exact range selection and interpolation,
segment isolation, active timestamp attachments and spare capacity, malformed
timestamps, acquisition playback rates, manifests, overlap/out-of-range input
rejection, batch rollback, overwrite protection, channel colors, spatial
averaging, motion endpoints, and the existing CZI validation paths.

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

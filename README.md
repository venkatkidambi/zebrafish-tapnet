# CZI → interpolated video → dense TAP tracking

A small C++17 / FFmpeg converter built for `sine_frequency_sweep_somites_PSM.czi`.
Reads the CZI directly, applies its channel display settings, interpolates frames,
and streams RGB to a separate FFmpeg process. No intermediate TIFF/PNG sequence,
Python runtime, OpenCV dependency, or neural model is needed for conversion.
The optional tracking stage below uses Python, PyTorch and Google's BootsTAPIR.

## Dense tracking result

**Video:** [output/sine_frequency_sweep_somites_PSM_tracked.mp4](output/sine_frequency_sweep_somites_PSM_tracked.mp4)

The completed run tracks **2,497 persistent 2D points** on the fluorescent tissue
across **132 original CZI time points**, then draws them on the existing
**1920 × 1920, 60 fps, 787-frame video**. It uses the official **BootsTAPIR v2**
weights with 512 × 512 inference and 16-point query batches on the Apple M3 Pro
GPU. Model inference and track assembly took 104.1 seconds in this run, excluding
decoding, loading the model, rendering, and validation.

Points have a fixed ID and color. Predictions flagged as uncertain/occluded or
outside the image are hidden. There is no re-seeding to make the cloud appear
denser after points are lost. At the final source frame, 1,264/2,497 points pass
the model's reliability rule; 1,055 pass it on every source frame. Overall,
86.65% of point/frame predictions pass. These are confidence statistics, **not
measured tracking accuracy**.

### Research and method choice (2026-11-24)

Google's [TAP repository](https://github.com/google-deepmind/tapnet) contains a
family of trackers: the original TAP-Net baseline, TAPIR, BootsTAPIR, TAPNext,
and TAPNext++. BootsTAPIR is the selected model for this short, offline, dense
run. It permits bounded point batches sharing one set of video features, and
Google's own [dense tracking implementation](https://github.com/google-deepmind/romo/blob/main/dense_tracks.py)
uses BootsTAPIR at 512 × 512 with 10,000 queries. This is a practical starting
point for this machine and sequence, not a demonstrated optimum for microscopy.

[BootsTAP](https://bootstap.github.io/) improves TAPIR using training on unlabeled
real videos. The official TAP repository recommends 512 × 512 as a useful
BootsTAPIR inference resolution. [TAPNext++](https://tap-next-plus-plus.github.io/)
is a newer online alternative designed for long sequences and re-detection;
its [implementation](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/tapnext/tapnext_torch.py)
combines image and query tokens in transformer blocks. Increasing the point
count consequently adds attention work. It was researched but not benchmarked
on this sequence; no claim of superiority over it is made here.

The pipeline uses the original 132 observations, exported losslessly as rendered
RGB with FFV1. It does **not** feed the five synthetic intensity blends between
observations into the model. At display frame `6*t`, the overlay uses source
prediction `t`; between them it linearly interpolates coordinates only when
both endpoints pass the confidence rule. The final source prediction is at
display frame 786. The video legend identifies interpolated display positions.
This interpolation is for viewing, not an extra measurement of tissue motion.

### Dense tracking setup and commands

The tested environment is Python 3.14, PyTorch 2.15.0 and macOS/Apple Silicon.
FFmpeg and FFprobe must be on PATH. The converter retains its independent C++
build and does not need the Python dependencies.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-tracking.txt
.venv/bin/python -m pip install --no-deps \
  https://github.com/google-deepmind/tapnet/archive/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b.zip
.venv/bin/python scripts/download_checkpoint.py

# Run once; the converter refuses to overwrite an existing output.
make
build/czi-video sine_frequency_sweep_somites_PSM.czi \
  output/sine_frequency_sweep_somites_PSM_source.mkv \
  --factor 1 --fps 10 --encoder ffv1

# Inspect seed_preview.png before inference on a different specimen.
.venv/bin/python scripts/dense_track.py prepare \
  output/sine_frequency_sweep_somites_PSM_source.mkv output/dense_bootstapir

.venv/bin/python scripts/dense_track.py track \
  output/sine_frequency_sweep_somites_PSM_source.mkv output/dense_bootstapir \
  --device mps --chunk 16

.venv/bin/python scripts/dense_track.py render output/dense_bootstapir \
  output/sine_frequency_sweep_somites_PSM_interpolated.mp4 \
  output/sine_frequency_sweep_somites_PSM_tracked.mp4 --factor 6

.venv/bin/python scripts/validate_tracking.py output/dense_bootstapir --device mps
make test
make test-tracking
```

Use `--device cuda` for a compatible CUDA installation, or `--device cpu` for
CPU execution; `auto` selects an available accelerator. Sandboxed execution may
hide Metal and require running the tracking command with GPU access. Unsupported
Metal operators may fall back to CPU, with PyTorch reporting this explicitly.
The completed run emitted no unsupported-operator fallback warnings.

The checkpoint is downloaded only from Google's storage URL and checked against
SHA256 `8493c7a69e02c85b9382fbb3c7b8b539b36bc08ede744b9e99feb739a0129f4b`.
The initial download also matched Google's `x-goog-hash` MD5 response header.
Loading uses `weights_only=True` and strict parameter matching. The TAPNet
revision is pinned and checked; inference does not access the network.

The default grid spacing is 16 original pixels (about 4.27 model pixels).
The seed region is the largest connected green-fluorescence foreground after
Otsu thresholding, closing, hole filling, and slight erosion. It is a sampling
heuristic, not a cell segmentation. The saved mask/preview was visually inspected
for this sequence. `--mask path.png` accepts a manually prepared full-resolution
mask; `--region full` samples the entire image; `--spacing 8` approximately
quadruples the point count. Choose a new output directory when changing inputs
or parameters. Identical tracking runs can resume their completed NPZ batches.

### Track data and quality checks

All run artifacts are under `output/dense_bootstapir/`:

| File | Contents |
| --- | --- |
| `tracks.npz` | All raw predictions, confidence, visibility, query positions and stable IDs |
| `run.json` | Source/model hashes, revision, software, dimensions and parameters |
| `seed_mask.png`, `seed_preview.png` | Reviewed first-frame sampling region and grid |
| `quality.json` | Visible counts, query error, step statistics and inference time |
| `validation.json`, `reverse_audit.npz` | Known-motion, official-code equivalence and reverse consistency checks |
| `overlay_0000.jpg`, `overlay_0393.jpg`, `overlay_0786.jpg` | First/middle/last overlay samples |
| `parts/` | Completed query batches for resuming inference |

`tracks` has shape `[point, source_frame, 2]` with `(x, y)` in original 1920 × 1920
raster pixels, where pixel centers are at `(column + 0.5, row + 0.5)`. `visible`,
`confidence`, `occlusion_logits` and `expected_dist_logits` have shape
`[point, source_frame]`. `query_xy` is in original pixels; `query_tyx` is in
**512 × 512 model coordinates**, ordered `(time, y, x)`. `point_id` preserves seed
order and `source_frame_index` is the original sample index. `playback_seconds`
uses the chosen 10 fps playback rate, not calibrated microscope time. Load with
`numpy.load(path, allow_pickle=False)`.

Following the [official PyTorch demo](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/colabs/torch_tapir_demo.ipynb),
confidence is `(1-sigmoid(occlusion)) * (1-sigmoid(expected_dist))` and must exceed
0.5. Finite, in-bounds coordinates are additionally required. Low-confidence
coordinates remain in the archive for inspection; always apply `visible` when
using predictions. The model's confidence is not calibrated for this specimen.

Validation performed on this run:

- All ten converter integration tests and all five tracking tests passed.
  Tracking tests cover rectangular coordinate scaling, pixel centers, exact
  frame alignment, occlusion boundaries, invalid coordinates, equivalence of
  query-feature extraction, actual video encoding, and overwrite protection.
- Sampled original frames 0, 33, 66, 99 and 131 aligned with every sixth frame
  of the existing MP4; mean absolute RGB differences were 1.79–1.97/255, including
  H.264 compression and chroma subsampling.
- FFprobe decoded/counted all 787 output frames and verified the dimensions
  and playback rate. First/middle/last overlay images were visually inspected.
- Chunked inference agrees with the official `forward()` on a pretrained-model
  check: maximum coordinate difference **0.000031 model pixels**; logit
  differences below 0.000086.
- A known translation of **(+30, −18.75) original pixels** applied to the first
  image produced median error **1.66 px**, 95th percentile **7.40 px**, and maximum
  **8.70 px**, across 64 sampled points.
- A reverse-time audit of 64 points visible at both endpoints produced median
  return error **7.77 px**, 95th percentile **19.86 px**, and maximum **30.71 px**.
  The median mutually visible trajectory disagreement was **6.25 px**. Only
  30/64 returned within 7.5 px (two model pixels). This is evidence of residual
  tracking uncertainty even for model-confident points, not an accuracy pass.

These are 2D image correspondences, not a reconstructed 3D point cloud, segmented
cells, or guaranteed material-point trajectories. Repetitive cellular texture,
blur, fluorescence changes and out-of-plane motion can cause drift. The checks
support correct pipeline wiring and quantify some errors; they do not establish
ground-truth biological accuracy. Quantitative cell-level motion would require
manual landmark validation, and potentially microscopy-specific model tuning.

## Result for the supplied sequence

`output/sine_frequency_sweep_somites_PSM_interpolated.mp4`

| Property | Value |
| --- | --- |
| Input | 1,947,608,448 bytes; 132 time points; 2 channels; Gray16 |
| Resolution | 1920 × 1920, retained in output |
| Channel display | Cam1 green, Cam2 red; CZI brightness limits retained |
| Source playback rate | 10 time points/second, chosen for visualization |
| Interpolation | 6× linear; five synthetic frames between original frames |
| Video | H.264, 60 fps, 787 frames, 13.116667 seconds |
| Size | 81,627,052 bytes (77.85 MiB) |
| Measured conversion | 10.54 seconds, about 74.6 output frames/second |
| Encoder used | `libx264`, ultrafast, CRF 18, 4 threads |

Measured on this Apple Silicon workspace with the installed FFmpeg. Includes
parsing, LUT creation, the hardware encoder availability probe, rendering,
interpolation, encoding, and MP4 finalization. Input pages may have been cached
from the preview; this is a single observed run, not a cold-cache benchmark.
FFprobe decoded and counted all 787 frames. VideoToolbox was unavailable in this
environment, so automatic selection used the CPU fallback.

## Build and run

Requires a C++17 compiler, Make, libxml2 development headers and `xml2-config`,
plus FFmpeg on `PATH`. Tests additionally require Python 3 and FFprobe.
On macOS, install the Xcode Command Line Tools and FFmpeg. On Linux, install your
distribution's C++ build tools, libxml2 development package, and FFmpeg.

```sh
make
build/czi-video sine_frequency_sweep_somites_PSM.czi --inspect
mkdir -p output
build/czi-video sine_frequency_sweep_somites_PSM.czi output/movie.mp4
make test
```

Existing outputs are never overwritten. Choose a new filename for a rerun.
The repository ignores source CZI data, generated videos, and build products.

```sh
# Fast, smaller preview: 960 × 960, first 20 time points.
build/czi-video sine_frequency_sweep_somites_PSM.czi output/small.mp4 \
  --downsample 2 --limit 20

# Slower motion-compensated interpolation, with spatial reduction to contain cost.
build/czi-video sine_frequency_sweep_somites_PSM.czi output/motion.mp4 \
  --downsample 2 --mode motion

# One channel in grayscale, with twofold temporal interpolation at 20 fps.
build/czi-video sine_frequency_sweep_somites_PSM.czi output/channel0.mp4 \
  --channel 0 --fps 10 --factor 2

# Explicit hardware encoding; fails if the hardware session cannot be created.
build/czi-video sine_frequency_sweep_somites_PSM.czi output/hardware.mp4 \
  --encoder h264_videotoolbox

# Losslessly encode the rendered 8-bit RGB frames, preserving their colors.
build/czi-video sine_frequency_sweep_somites_PSM.czi output/rendered.mkv \
  --encoder ffv1
```

`--encoder auto` probes Apple VideoToolbox at the requested resolution/rate,
then falls back to `libx264`. Hardware mode uses 20 Mbps; CPU mode uses CRF 18.
`--threads` controls FFmpeg encoder/filter threading (default 4).
`--ffmpeg PATH` selects a different FFmpeg installation.

## Interpolation and timing

The default performs **linear intensity blending**, not optical flow. For each
pair A/B it emits A followed by intermediate mixtures, then eventually B. A
single final source frame is emitted at the end. There are exactly
`(N - 1) × factor + 1` output frames, so the first and last source samples keep
their intended timestamps. Video duration includes one output-frame display
interval after the final timestamp. A one-frame input produces one frame.

Weights use 16 fractional bits and rounding; the difference from ideal linear
interpolation is at most one 8-bit level. Original rendered samples are passed
through unchanged before video encoding. H.264 itself is lossy.

`--mode motion` uses FFmpeg `minterpolate` with EPZS block search, 16-pixel
blocks, a search parameter of 16, and overlapped motion compensation. End padding
provides filter lookahead; output is trimmed to the same frame count as linear
mode. It costs substantially more CPU and can introduce motion artifacts.
Linear blending can produce ghosting when objects move significantly.

`--fps` is a **playback choice**, not an inferred acquisition rate. The converter
orders frames by T and assumes equal playback spacing. It does not resample the
CZI timestamp attachment, calibrate physical time, or compensate for irregular
acquisition intervals. At the defaults, source sample T appears every 0.1 seconds.

## Efficiency and data handling

- Reads the active CZI directory, ignoring stale/unreferenced subblocks.
- Memory maps the input and directly reads native little-endian Gray16 pixels.
  It does not allocate a complete decoded stack or copy raw planes.
- Builds one fixed 65,536-entry color lookup table per selected channel from
  CZI display low/high, gamma, and RGB values. Fixed scaling prevents flicker
  from per-frame automatic contrast. Missing display settings use full-range white.
- Uses three reusable RGB frame buffers, about **31.6 MiB** at 1920 × 1920,
  plus about 192 KiB per channel LUT. This is not total process RSS: the file
  mapping, operating-system page cache, and FFmpeg have additional memory costs.
- Uses integer multiply/add/shift blending, suitable for compiler SIMD
  vectorization, with no per-pixel division in the temporal interpolation loop.
- Streams through a pipe with backpressure; encoding runs concurrently with
  rendering. There is no unbounded queue or intermediate image write/read cycle.
- Optional integer box downsampling averages 16-bit source pixels before display
  mapping and reduces subsequent blending/encoding work quadratically. The factor
  must divide both source dimensions.
- Launches FFmpeg with literal argument arrays, handles partial pipe writes and
  encoder errors, and publishes a completed output atomically without overwriting
  an existing file. Errors remove the partial output; a forced process kill can
  leave a `.partial.<pid>` file.

The output is a visualization: CZI display mapping clips/scales the original
16-bit data to 8-bit RGB. Channels are additively composited with saturation;
H.264 uses YUV420 chroma subsampling, and odd dimensions get right/bottom padding.
FFV1 preserves the rendered RGB, not the original 16-bit measurements. Keep the
CZI for quantitative analysis; interpolated frames are synthetic.

## Supported CZI subset

Deliberately supports the supplied file's fast path: a single-part CZI with DV
directory entries, uncompressed full-resolution Gray16 planes, consistent X/Y,
contiguous time indices, and the same channels at every time point. Other
dimensions must be singletons at zero. Display channels are associated by their
order in the metadata. The input must remain unchanged during conversion.

Compressed data, tiles/mosaics, pyramids, nonzero Z/scene/view coordinates,
multi-sample dimensions inside one subblock, missing planes, duplicate planes,
and multipart files are rejected explicitly. This is not a general CZI decoder.
For additional CZI variants, integrate [ZEISS libCZI](https://github.com/ZEISS/libczi).
The implementation targets POSIX systems (macOS/Linux), not native Windows.

Format references: [ZEISS CZI format](https://www.zeiss.com/microscopy/en/products/software/zeiss-zen/czi-image-file-format.html),
[ZISRAW specification](https://www.physics.hmc.edu/~gerbode/wppriv/wp-content/uploads/2012/06/DS_ZISRAW-FileFormat_Rel_ZEN2011.pdf).
Motion filter reference: [FFmpeg minterpolate](https://ffmpeg.org/ffmpeg-filters.html#minterpolate).

## Verification

`make test` runs ten integration tests against small synthetic CZI fixtures and
actual FFmpeg encoding/decoding. They cover exact linear midpoint/endpoints,
expanded subblock headers, stale directory data, channel colors and selection,
spatial averages, one-frame/limited input, odd dimensions, motion output count
and endpoints, unsupported compression, truncation, missing channels, argument
validation, literal filenames, failed encoders, and overwrite protection.

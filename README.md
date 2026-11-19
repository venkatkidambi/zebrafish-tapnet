# CZI → interpolated video

A small C++17 / FFmpeg converter built for `sine_frequency_sweep_somites_PSM.czi`.
Reads the CZI directly, applies its channel display settings, interpolates frames,
and streams RGB to a separate FFmpeg process. No intermediate TIFF/PNG sequence,
Python runtime, OpenCV dependency, or neural model is needed for conversion.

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

"""Dense, persistent 2D tracks using Google's official PyTorch BootsTAPIR.

Inference evaluates EVERY frame of the supplied video, including any synthetic
frames already present. Rendering never re-seeds IDs. Factor 1 draws direct
predictions; larger rendering factors interpolate predictions for display only.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

import cv2
import numpy as np

TAPNET_REVISION = "ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b"
CHECKPOINT_URL = "https://storage.googleapis.com/dm-tapnet/bootstap/bootstapir_checkpoint_v2.pt"
CHECKPOINT_SHA256 = "8493c7a69e02c85b9382fbb3c7b8b539b36bc08ede744b9e99feb739a0129f4b"


def sha256(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_json(path, data):
    temp = path.with_suffix(".json.partial")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def atomic_npz(path, **arrays):
    temp = path.with_suffix(".npz.partial")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temp.replace(path)


def probe(path):
    data = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames",
        "-of", "json", str(path),
    ]))["streams"][0]
    a, b = map(int, data["r_frame_rate"].split("/"))
    return dict(width=data["width"], height=data["height"],
                frames=int(data["nb_read_frames"]), fps=a / b,
                fps_fraction=data["r_frame_rate"])


def normalize_frames(frames, device):
    import torch
    # uint8 -> float32 allocates independent storage, permitting in-place scaling.
    # NumPy may regard a singleton reversed axis as C-contiguous while retaining
    # its negative stride. ascontiguousarray alone does not fix that case.
    frames = frames.copy(order="C") if any(s < 0 for s in frames.strides) else np.ascontiguousarray(frames)
    return torch.from_numpy(frames).to(device=device, dtype=torch.float32)[None].div_(127.5).sub_(1)


def feature_grids_batched(model, frames, device, batch_size=8, progress=None):
    """Exact per-frame CNN extraction with bounded intermediate activation memory.

    Cache each unique spatial resolution once. All frames remain together for
    the subsequent temporal trajectory refinement; no temporal windows or resets.
    Caller must use torch.inference_mode() and model.eval().
    """
    import torch
    from tapnet.torch import tapir_model
    if not len(frames) or batch_size < 1:
        raise ValueError("Feature extraction requires frames and a positive batch size")
    cache = {}
    resolutions = None
    for begin in range(0, len(frames), batch_size):
        end = min(begin + batch_size, len(frames))
        video = normalize_frames(frames[begin:end], device)
        local = model.get_feature_grids(video, is_training=False)
        if resolutions is None:
            resolutions = tuple(local.resolutions)
            for key, low, high in zip(resolutions, local.lowres, local.hires):
                if key not in cache:
                    cache[key] = tuple(torch.empty((1, len(frames), *f.shape[2:]),
                                                   dtype=f.dtype, device=f.device) for f in (low, high))
        elif tuple(local.resolutions) != resolutions:
            raise RuntimeError("Feature resolutions changed between frame batches")
        copied = set()
        for key, low, high in zip(resolutions, local.lowres, local.hires):
            if key not in copied:
                cache[key][0][:, begin:end].copy_(low)
                cache[key][1][:, begin:end].copy_(high)
                copied.add(key)
        del local, video, low, high
        if progress:
            progress(end, len(frames))
    return tapir_model.FeatureGrids(tuple(cache[k][0] for k in resolutions),
                                    tuple(cache[k][1] for k in resolutions), resolutions)


def input_provenance(source, info, manifest_path=None):
    """Distinguish acquired observations from pre-existing synthetic inputs."""
    index = np.arange(info["frames"], dtype=np.int32)
    arrays = dict(input_frame_index=index)
    metadata = dict(inference="Every input video frame; no temporal subsampling")
    if manifest_path is None:
        metadata["input_frame_origin"] = "Unspecified by caller"
        return metadata, arrays
    manifest = json.loads(manifest_path.read_text())
    candidates = [s for s in manifest["segments"]
                  if (manifest_path.parent / s["video"]).resolve() == source.resolve()]
    if len(candidates) != 1:
        raise ValueError("Source video must match exactly one split-manifest segment")
    segment = candidates[0]
    factor = manifest["factor"]
    times = np.asarray(segment["source_timestamps_seconds"], np.float64)
    if (not isinstance(factor, int) or factor < 1
        or info["frames"] != segment["video_frames"]
        or info["frames"] != (len(times)-1)*factor+1
        or (info["height"], info["width"]) != (manifest["height"], manifest["width"])
        or not np.isclose(info["fps"], segment["video_fps"], atol=1e-5, rtol=0)
        or not np.isfinite(times).all() or not (np.diff(times) > 0).all()):
        raise ValueError("Input video or timestamps disagree with split manifest")
    is_original = index % factor == 0
    arrays.update(is_original_observation=is_original,
                  czi_frame_index=np.where(is_original, segment["start_frame"]+index//factor, -1),
                  source_frame_position=segment["start_frame"]+index.astype(np.float64)/factor,
                  acquisition_time_seconds=np.interp(index/factor, np.arange(len(times)), times))
    metadata.update(input_frame_origin="Acquired frames plus linear intensity blends",
                    input_interpolation_factor=factor, original_observations=int(is_original.sum()),
                    synthetic_input_frames=int((~is_original).sum()), nominal_hz=segment["nominal_hz"],
                    segment_label=segment["label"], split_manifest=str(manifest_path.resolve()),
                    split_manifest_sha256=sha256(manifest_path),
                    synthetic_time="Linearly interpolated acquisition times; not new measurements")
    return metadata, arrays


def read_video(path, size):
    cap = cv2.VideoCapture(str(path))
    frames, first = [], None
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if first is None:
                first = bgr.copy()
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    if not frames:
        raise ValueError("Video has no decoded frames")
    return np.stack(frames), first


def tissue_mask(first_bgr):
    """Green fluorescence foreground heuristic, reviewed via saved mask/preview.

    This selects a region for sampling, not cell segmentation or tracking truth.
    """
    h, w = first_bgr.shape[:2]
    green = cv2.resize(first_bgr[..., 1], (512, 512), interpolation=cv2.INTER_AREA)
    green = cv2.GaussianBlur(green, (0, 0), 3)
    _, mask = cv2.threshold(green, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        raise ValueError("No foreground found; provide --mask or use --region full")
    mask = np.uint8(labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))) * 255
    # Padding guarantees a background flood seed even if tissue touches edges.
    padded = np.pad(mask, 1)
    flood = padded.copy()
    cv2.floodFill(flood, None, (0, 0), 255)
    mask = (padded | cv2.bitwise_not(flood))[1:-1, 1:-1]
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0


def seed_grid(mask, spacing):
    if spacing < 1:
        raise ValueError("Grid spacing must be positive")
    h, w = mask.shape
    yy, xx = np.meshgrid(np.arange(spacing // 2, h, spacing),
                         np.arange(spacing // 2, w, spacing), indexing="ij")
    keep = mask[yy, xx]
    # TAPIR uses raster coordinates: centers are (column + .5, row + .5).
    xy = np.stack([xx[keep] + .5, yy[keep] + .5], axis=-1).astype(np.float32)
    if not len(xy):
        raise ValueError("No grid points in the selected region")
    return xy


def to_queries(xy, original_hw, size):
    h, w = original_hw
    queries = np.zeros((len(xy), 3), np.float32)
    queries[:, 1] = xy[:, 1] * size / h
    queries[:, 2] = xy[:, 0] * size / w
    return queries


def reliable(tracks, confidence, width, height, threshold):
    return (np.isfinite(tracks).all(axis=-1) & np.isfinite(confidence)
            & (confidence > threshold) & (tracks[..., 0] >= 0)
            & (tracks[..., 0] < width) & (tracks[..., 1] >= 0)
            & (tracks[..., 1] < height))


def interpolate_tracks(tracks, visible, frame, factor):
    """N,T,2 -> N,2; synthetic positions require reliable BOTH endpoints."""
    if factor < 1 or frame < 0 or frame > (tracks.shape[1] - 1) * factor:
        raise ValueError("Overlay frame outside source interval")
    left, remainder = divmod(frame, factor)
    if remainder == 0:
        return tracks[:, left], visible[:, left]
    alpha = remainder / factor
    return ((1 - alpha) * tracks[:, left] + alpha * tracks[:, left + 1],
            visible[:, left] & visible[:, left + 1])


def colors_for(xy, width, height):
    hsv = np.zeros((len(xy), 1, 3), np.uint8)
    hsv[:, 0, 0] = 85 + ((xy[:, 0] / width * 43 + xy[:, 1] / height * 43) % 85).astype(np.uint8)
    hsv[:, 0, 1:] = (160, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[:, 0]


def draw_points(frame, xy, visible, colors, radius=2):
    for point, color in zip(xy[visible], colors[visible]):
        center = tuple(np.rint(point - .5).astype(int))
        cv2.circle(frame, center, radius + 1, (15, 15, 15), -1, cv2.LINE_AA)
        cv2.circle(frame, center, radius, tuple(map(int, color)), -1, cv2.LINE_AA)
    return frame


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def save_seed_preview(output, mask, first, xy, radius=3):
    write_image(output / "seed_mask.png", mask.astype(np.uint8) * 255)
    preview = draw_points(first.copy(), xy, np.ones(len(xy), bool),
                          colors_for(xy, first.shape[1], first.shape[0]), radius)
    write_image(output / "seed_preview.png", preview)


def prepare(args, save=True):
    info = probe(args.source)
    frames, first = read_video(args.source, args.size)
    if len(frames) != info["frames"]:
        raise ValueError("Decoder frame count disagrees with FFprobe")
    if args.mask:
        mask = cv2.imread(str(args.mask), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != first.shape[:2]:
            raise ValueError("Mask must match source frame dimensions")
        mask = mask > 0
    else:
        mask = tissue_mask(first) if args.region == "tissue" else np.ones(first.shape[:2], bool)
    xy = seed_grid(mask, args.spacing)
    args.output.mkdir(parents=True, exist_ok=True)
    if save:
        save_seed_preview(args.output, mask, first, xy, max(1, min(3, args.spacing//5)))
    print(f"Prepared {len(frames)} input video frames; {len(xy)} points; "
          f"foreground {mask.mean():.1%}; model input {args.size}x{args.size}", flush=True)
    return info, frames, first, xy, mask


def track(args):
    # Set before importing torch. Unsupported Metal ops report their CPU fallback.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch
    from tapnet.torch import tapir_model

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable in this execution context")
    info, frames, first, xy, mask = prepare(args, save=False)
    queries = to_queries(xy, first.shape[:2], args.size)
    provenance, frame_arrays = input_provenance(args.source, info, args.segment_manifest)
    direct_url = json.loads(importlib.metadata.distribution("tapnet").read_text("direct_url.json") or "{}")
    if TAPNET_REVISION not in direct_url.get("url", ""):
        raise RuntimeError("Install the pinned official TAPNet revision documented in README.md")
    config = dict(schema=2, model="BootsTAPIR", tapnet_revision=TAPNET_REVISION,
                  source=str(args.source.resolve()), source_sha256=sha256(args.source),
                  checkpoint_sha256=sha256(args.checkpoint), checkpoint_url=CHECKPOINT_URL,
                  video=info, input_size=args.size, spacing=args.spacing,
                  query_sha256=hashlib.sha256(queries.tobytes()).hexdigest(),
                  points=len(xy), device=device, torch=torch.__version__,
                  query_chunk=args.chunk, confidence_threshold=args.threshold,
                  feature_frame_batch=args.feature_batch, input_provenance=provenance,
                  coordinates="xy raster pixels; pixel centers at column+0.5,row+0.5",
                  time="source frame index; fps is playback, not acquisition time")
    config_path = args.output / "run.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Output belongs to a different run; choose a new output directory")
    if config["checkpoint_sha256"] != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint checksum does not match the official BootsTAPIR v2 weights")
    atomic_json(config_path, config)
    save_seed_preview(args.output, mask, first, xy, max(1, min(3, args.spacing//5)))
    parts_dir = args.output / "parts"
    parts_dir.mkdir(exist_ok=True)
    if (args.output / "tracks.npz").exists() and (args.output / "quality.json").exists():
        print(f"Completed matching run already exists: {args.output}", flush=True)
        return
    model = tapir_model.TAPIR(pyramid_level=1, feature_extractor_chunk_size=4)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
    model = model.eval().to(device)
    query_tensor = torch.from_numpy(queries)[None].to(device)
    frame_count = len(frames)
    start = time.monotonic()
    print(f"Extracting shared video features on {device}...", flush=True)
    with torch.inference_mode():
        def feature_progress(done, total):
            if done % 64 == 0 or done == total:
                print(f"Features: {done}/{total} frames", flush=True)
        features = feature_grids_batched(model, frames, device, args.feature_batch, feature_progress)
        # All queries are at frame zero. Only this frame is needed for sampling
        # query descriptors (equivalent to 3D sampling at integer time zero).
        first_features = tapir_model.FeatureGrids(
            tuple(f[:, :1] for f in features.lowres),
            tuple(f[:, :1] for f in features.hires), features.resolutions)
        first_video = normalize_frames(frames[:1], device)
        query_features = model.get_query_features(first_video, False, query_tensor, first_features)
        del first_video, first_features, frames
        if device == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
            print(f"Feature cache allocated: {torch.mps.current_allocated_memory()/2**30:.2f} GiB; "
                  f"Metal recommended working set: {torch.mps.recommended_max_memory()/2**30:.2f} GiB", flush=True)
        print(f"Features ready in {time.monotonic() - start:.1f}s", flush=True)
        for begin in range(0, len(xy), args.chunk):
            end = min(begin + args.chunk, len(xy))
            part = parts_dir / f"{begin:06d}_{end:06d}.npz"
            if part.exists():
                with np.load(part, allow_pickle=False) as saved:
                    if saved["tracks"].shape != (end - begin, frame_count, 2):
                        raise ValueError(f"Invalid resume chunk {part}")
                continue
            qf = tapir_model.QueryFeatures(
                tuple(f[:, begin:end] for f in query_features.lowres),
                tuple(f[:, begin:end] for f in query_features.hires), query_features.resolutions)
            estimates = model.estimate_trajectories(
                (args.size, args.size), False, features, qf,
                query_tensor[:, begin:end], query_chunk_size=args.chunk)
            # Exactly the averaging used by the official TAPIR.forward method.
            p = model.num_pips_iter
            values = {key: torch.stack(estimates[key][p::p]).mean(0)[0]
                      for key in ("tracks", "occlusion", "expected_dist")}
            conf = (1 - torch.sigmoid(values["occlusion"])) * (1 - torch.sigmoid(values["expected_dist"]))
            tracks = values["tracks"].cpu().numpy() * np.array(
                [info["width"] / args.size, info["height"] / args.size], np.float32)
            arrays = dict(tracks=tracks, confidence=conf.cpu().numpy(),
                          occlusion_logits=values["occlusion"].cpu().numpy(),
                          expected_dist_logits=values["expected_dist"].cpu().numpy())
            if not all(np.isfinite(v).all() for v in arrays.values()):
                raise RuntimeError(f"Nonfinite model result in points {begin}:{end}")
            atomic_npz(part, **arrays)
            del estimates, values, conf, qf
            elapsed = time.monotonic() - start
            if end % (args.chunk * 8) == 0 or end == len(xy):
                print(f"Tracked {end}/{len(xy)} points across {frame_count} frames; {elapsed:.1f}s elapsed", flush=True)
        combined = {k: [] for k in ("tracks", "confidence", "occlusion_logits", "expected_dist_logits")}
        for begin in range(0, len(xy), args.chunk):
            end = min(begin + args.chunk, len(xy))
            with np.load(parts_dir / f"{begin:06d}_{end:06d}.npz", allow_pickle=False) as saved:
                for key in combined:
                    combined[key].append(saved[key])
        combined = {k: np.concatenate(v) for k, v in combined.items()}
        visible = reliable(combined["tracks"], combined["confidence"], info["width"], info["height"], args.threshold)
        atomic_npz(args.output / "tracks.npz", **combined, visible=visible, query_xy=xy,
                   query_tyx=queries, **frame_arrays,
                   point_id=np.arange(len(xy)), playback_seconds=np.arange(frame_count) / info["fps"])
    summary = tracking_summary(combined["tracks"], visible, xy)
    summary["inference_wall_seconds"] = time.monotonic() - start
    summary["input_provenance"] = provenance
    atomic_json(args.output / "quality.json", summary)
    print(json.dumps({k:v for k,v in summary.items() if k != "visible_per_frame"}, indent=2), flush=True)


def tracking_summary(tracks, visible, queries):
    anchor = np.linalg.norm(tracks[:, 0] - queries, axis=-1)
    step = np.linalg.norm(np.diff(tracks, axis=1), axis=-1)
    good_steps = step[visible[:, :-1] & visible[:, 1:]]
    return dict(points=len(tracks), source_frames=tracks.shape[1],
                visible_per_frame=visible.sum(0).tolist(),
                visible_fraction=float(visible.mean()),
                visible_all_frames=int(visible.all(1).sum()),
                query_error_px_median=float(np.median(anchor)),
                query_error_px_max=float(anchor.max()),
                reliable_step_px_percentiles=(np.percentile(good_steps, [50, 95, 99, 100]).tolist()
                                              if good_steps.size else []),
                accuracy_status="Not ground-truth validated; model confidence is not biological accuracy")


def render(args):
    config = json.loads((args.run / "run.json").read_text())
    source_info = config["video"]
    overlay_info = probe(args.video)
    expected = (source_info["frames"] - 1) * args.factor + 1
    if (overlay_info["frames"] != expected
        or overlay_info["width"] != source_info["width"]
        or overlay_info["height"] != source_info["height"]
        or not np.isclose(overlay_info["fps"], source_info["fps"] * args.factor)):
        raise ValueError("Overlay geometry, frame count or fps does not match the source/factor")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError(args.output)
    if args.factor == 1 and "source_sha256" in config and sha256(args.video) != config["source_sha256"]:
        raise ValueError("Direct overlay must use exactly the video used for inference")
    with np.load(args.run / "tracks.npz", allow_pickle=False) as data:
        tracks, visible, queries = data["tracks"], data["visible"], data["query_xy"]
    if tracks.shape != (config["points"], source_info["frames"], 2) or visible.shape != tracks.shape[:2]:
        raise ValueError("Tracking arrays do not match run metadata")
    w, h = overlay_info["width"], overlay_info["height"]
    colors = colors_for(queries, w, h)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.stem + ".partial." + uuid.uuid4().hex + ".mp4")
    cap = cv2.VideoCapture(str(args.video))
    encoder = subprocess.Popen([
        "ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", overlay_info["fps_fraction"], "-i", "pipe:0", "-an",
        "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-threads", "4",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary),
    ], stdin=subprocess.PIPE)
    samples = {0, expected // 2, expected - 1}
    try:
        for index in range(expected):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Overlay decode ended early at {index}")
            xy, good = interpolate_tracks(tracks, visible, index, args.factor)
            # The supplied specimen touches the upper edge; place the legend
            # below the tissue so its dense cloud does not obscure the text.
            legend_top = max(0, h - 92)
            shade = frame[legend_top:, :min(w, 1340)].copy()
            frame[legend_top:, :shade.shape[1]] = (shade * .25).astype(np.uint8)
            draw_points(frame, xy, good, colors, args.radius)
            frequency = config.get("input_provenance", {}).get("nominal_hz")
            prefix = "BootsTAPIR" + (f" | {frequency:g} Hz" if frequency is not None else "")
            label = f"{prefix} | {int(good.sum())}/{len(queries)} confident points | input {index / args.factor:.2f}"
            cv2.putText(frame, label, (18, legend_top + 34), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2, cv2.LINE_AA)
            text = "Direct model prediction" if index % args.factor == 0 else "Interpolated display positions"
            input_factor = config.get("input_provenance", {}).get("input_interpolation_factor", 1)
            if args.factor == 1 and input_factor > 1:
                text += " | " + ("acquired input" if index % input_factor == 0 else "blended input")
            cv2.putText(frame, text + " | 2D image tracks", (18, legend_top + 70), cv2.FONT_HERSHEY_SIMPLEX, .7, (220, 220, 220), 1, cv2.LINE_AA)
            if index in samples:
                write_image(args.run / f"overlay_{index:04d}.jpg", frame)
            encoder.stdin.write(frame.tobytes())
        if cap.read()[0]:
            raise RuntimeError("Overlay contains unexpected extra frames")
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg failed to encode the overlay")
        verified = probe(temporary)
        if verified != overlay_info:
            raise RuntimeError(f"Encoded overlay verification failed: {verified}")
        # Atomic no-clobber publication on the same filesystem.
        os.link(temporary, args.output)
        temporary.unlink()
    except BaseException:
        if encoder.poll() is None:
            encoder.kill()
        encoder.wait()
        temporary.unlink(missing_ok=True)
        raise
    finally:
        cap.release()
    atomic_json(args.output.with_suffix(".json"), dict(
        video=verified, input_video=str(args.video.resolve()),
        input_sha256=sha256(args.video), tracks_sha256=sha256(args.run / "tracks.npz"),
        factor=args.factor, position_source=("Direct model prediction at every input frame" if args.factor == 1
                                             else "Linear interpolation; both endpoints must be reliable")))
    print(f"Verified overlay: {args.output} ({expected} frames)", flush=True)


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    for name in ("prepare", "track"):
        p = sub.add_parser(name)
        p.add_argument("source", type=Path)
        p.add_argument("output", type=Path)
        p.add_argument("--size", type=int, choices=(256, 512), default=512)
        p.add_argument("--spacing", type=int, default=16, help="Grid spacing in original pixels")
        p.add_argument("--region", choices=("tissue", "full"), default="tissue")
        p.add_argument("--mask", type=Path, help="Optional full-resolution binary seed mask")
        if name == "track":
            p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/bootstapir_checkpoint_v2.pt"))
            p.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
            p.add_argument("--chunk", type=int, default=16)
            p.add_argument("--threads", type=int, default=4)
            p.add_argument("--threshold", type=float, default=.5)
            p.add_argument("--feature-batch", type=int, default=8, help="Frame batch for per-frame CNN extraction")
            p.add_argument("--segment-manifest", type=Path, help="Split provenance: observed vs synthetic input frames")
    p = sub.add_parser("render")
    p.add_argument("run", type=Path)
    p.add_argument("video", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--factor", type=int, default=6)
    p.add_argument("--radius", type=int, default=2)
    return root


def main():
    args = parser().parse_args()
    for option in ("spacing", "chunk", "threads", "factor", "radius", "feature_batch"):
        if hasattr(args, option) and getattr(args, option) <= 0:
            raise ValueError(f"--{option} must be positive")
    if hasattr(args, "threshold") and not 0 <= args.threshold <= 1:
        raise ValueError("--threshold must be between zero and one")
    {"prepare": prepare, "track": track, "render": render}[args.command](args)


if __name__ == "__main__":
    main()

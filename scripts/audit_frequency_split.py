"""Audit this specimen's frequency split from coarse image motion and CZI time.

The C++ converter supplies a temporary 2x-downsampled, lossless green-channel
video and timestamps. No TAP model is run. Only the small motion table and audit
are retained. This dataset-specific audit does not assign actuator clock times.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

# Half-resolution rectangles covering three different tissue regions.
ROIS = [(150, 175, 525, 525), (475, 500, 900, 825), (100, 0, 350, 325)]
SEARCH_MARGINS = [40, 60, 40]  # Half-resolution pixels; lower tissue moves farther.


def measure(video):
    cap = cv2.VideoCapture(str(video))
    references, rows = [], []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[:2] != (960, 960):
                raise ValueError("Audit ROIs are specific to this 1920x1920 specimen")
            frame = cv2.GaussianBlur(frame[..., 1].astype(np.float32), (0, 0), 1.5)
            row = []
            for i, (x0, y0, x1, y1) in enumerate(ROIS):
                margin = SEARCH_MARGINS[i]
                if not rows:
                    references.append(frame[y0+margin:y1-margin, x0+margin:x1-margin].copy())
                corr = cv2.matchTemplate(frame[y0:y1, x0:x1], references[i], cv2.TM_CCOEFF_NORMED)
                _, score, _, (x, y) = cv2.minMaxLoc(corr)
                if not (0 < x < corr.shape[1]-1 and 0 < y < corr.shape[0]-1):
                    raise ValueError(f"Motion reaches search boundary at frame {len(rows)}, ROI {i}: {(x,y)}, score {score}; revise ROI/search")
                shifts = []
                for left, mid, right in [(corr[y,x-1],corr[y,x],corr[y,x+1]),
                                         (corr[y-1,x],corr[y,x],corr[y+1,x])]:
                    denominator = left - 2*mid + right
                    shifts.append(float(.5*(left-right)/denominator) if denominator else 0.)
                row.extend([(x + shifts[0] - margin)*2, (y + shifts[1] - margin)*2, score])
            rows.append(row)
    finally:
        cap.release()
    result = np.asarray(rows)
    if result.ndim != 2 or result.shape[1] != 9 or not np.isfinite(result).all():
        raise ValueError("Invalid motion measurements")
    if result[:, [2, 5, 8]].min() < .8:
        raise ValueError(f"Template correlation too weak: minima {result[:, [2,5,8]].min(0)}, frames {result[:, [2,5,8]].argmin(0)}")
    return result


def design(t, frequency, harmonics=False):
    columns = [np.ones(len(t)), t]
    if frequency:
        columns += [np.sin(2*np.pi*frequency*t), np.cos(2*np.pi*frequency*t)]
        if harmonics and frequency < 2:
            columns += [np.sin(4*np.pi*frequency*t), np.cos(4*np.pi*frequency*t)]
    return np.column_stack(columns)


def residual(x, y):
    fit = np.linalg.lstsq(x, y, rcond=None)[0]
    return float(np.sum((y-x@fit)**2))


def analyze(t, motion, segments):
    signals = []
    for i in range(3):
        xy = motion[:, 3*i:3*i+2]
        _, _, axes = np.linalg.svd(xy-xy.mean(0), full_matrices=False)
        signal = xy @ axes[0]
        signals.append((signal-signal.mean()) / signal.std())
    signals = np.column_stack(signals)
    n = len(t)
    costs = []
    # Enumerate breakpoints for ordered .5/1/2 Hz regimes plus a resting tail.
    # Baseline/drift and optional low-frequency second harmonics accommodate
    # non-sinusoidal tissue response. All candidate models have the same terms.
    for frequency in [.5, 1., 2., 0.]:
        x = design(t, frequency, harmonics=True)
        cost = np.full((n+1, n+1), np.inf)
        for lo in range(n):
            for hi in range(lo+max(x.shape[1]+2, 5), n+1):
                cost[lo, hi] = residual(x[lo:hi], signals[lo:hi])
        costs.append(cost)
    candidates = []
    for b in range(42, min(90, n)):
        for c in range(b+20, min(116, n-15)):
            for d in range(c+10, n-4):
                candidates.append((costs[0][0,b]+costs[1][b,c]+costs[2][c,d]+costs[3][d,n], b,c,d))
    if not candidates:
        raise ValueError("Sequence too short for this specimen's five-cycle protocol audit")
    fits = []
    for segment in segments:
        lo, hi, nominal = int(segment["start_frame"]), int(segment["end_frame_exclusive"]), float(segment["nominal_hz"])
        if not 0 <= lo < hi <= n:
            raise ValueError("Invalid audit segment range")
        estimates = []
        for k in range(3):
            choices = [(residual(design(t[lo:hi], f), signals[lo:hi,k]), float(f))
                       for f in np.linspace(.8*nominal, 1.2*nominal, 801)]
            estimates.append(min(choices)[1])
        fits.append(dict(label=segment["label"], start_frame=lo, end_frame_exclusive=hi,
                         nominal_hz=nominal, estimated_hz_by_roi=estimates,
                         acquisition_start_seconds=float(t[lo]), acquisition_end_seconds=float(t[hi-1]),
                         recorded_span_seconds=float(t[hi-1]-t[lo]),
                         protocol_cycles=5, nominal_protocol_duration_seconds=5/nominal))
    return dict(method="Three ROI normalized template correlations, PCA motion axes, ordered harmonic least-squares breakpoint search",
                rois_half_resolution=ROIS, search_margins_half_resolution=SEARCH_MARGINS,
                correlation_minima=motion[:, [2,5,8]].min(0).tolist(),
                best_breakpoints=[dict(residual=float(s), first_1hz_frame=b, first_2hz_frame=c, first_rest_frame=d)
                                  for s,b,c,d in sorted(candidates)[:8]],
                selected_segments=fits,
                excluded_frames=sorted(set(range(n))-set(i for s in fits for i in range(s["start_frame"],s["end_frame_exclusive"]))),
                boundary_policy="Conservative hand-reviewed ranges: omit switch frames 64 and 100; include final 2 Hz endpoint 118; omit rest 119..131",
                limitation="Image-inferred regimes, not measured actuator switch times. First 0.5 Hz recording is shorter than the nominal ten-second/five-cycle run; no missing samples are synthesized.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--segments", type=Path, default=Path("config/frequency_segments.csv"))
    parser.add_argument("--converter", type=Path, default=Path("build/czi-video"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.segments.open() as handle:
        segments = list(csv.DictReader(handle))
    with tempfile.TemporaryDirectory(prefix="czi-frequency-audit-") as tmp:
        tmp = Path(tmp)
        video, timestamps = tmp / "green.mkv", tmp / "timestamps.csv"
        subprocess.run([str(args.converter.resolve()), str(args.source), str(video), "--encoder", "ffv1",
                        "--channel", "0", "--downsample", "2", "--factor", "1",
                        "--timestamps", str(timestamps)], check=True)
        timing = np.genfromtxt(timestamps, delimiter=",", names=True)
        motion = measure(video)
        if len(motion) != len(timing):
            raise ValueError("Timestamp and decoded-frame counts differ")
        audit = analyze(timing["acquisition_seconds"], motion, segments)
        audit["source"] = str(args.source.resolve())
        audit["source_bytes"] = args.source.stat().st_size
        np.savetxt(tmp / "motion_audit.csv", np.column_stack([timing["frame"], timing["acquisition_seconds"], motion]),
                   delimiter=",", header="frame,acquisition_seconds,roi0_dx,roi0_dy,roi0_response,roi1_dx,roi1_dy,roi1_response,roi2_dx,roi2_dy,roi2_response", comments="")
        (tmp / "frequency_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n")
        # Copy only compact audit products; the temporary movie is deleted.
        for name in ("motion_audit.csv", "frequency_audit.json"):
            destination = args.output / name
            temporary = destination.with_suffix(destination.suffix + ".partial")
            temporary.write_bytes((tmp / name).read_bytes())
            temporary.replace(destination)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

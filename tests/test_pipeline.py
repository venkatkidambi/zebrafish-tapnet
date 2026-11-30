"""Small synthetic CZI files exercise parsing, interpolation, and actual FFmpeg I/O.

Python is used only for tests; conversion has no Python dependency.
"""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

BIN = str(Path(os.environ.get("CZI_VIDEO_BIN", "build/czi-video")).resolve())


def segment(name, payload):
    allocated = (len(payload) + 31) // 32 * 32
    return name.encode().ljust(16, b"\0") + struct.pack("<QQ", allocated, len(payload)) + payload.ljust(allocated, b"\0")


def entry(pos, t, c, w, h, compression=0, expanded=False):
    dims = [("X", 0, w), ("Y", 0, h), ("T", t, 1), ("C", c, 1)]
    if expanded:
        dims += [(x, 0, 1) for x in ["Z", "S", "M", "R", "H", "I", "V", "B"]]
    return struct.pack("<2siqiiB5xi", b"DV", 1, pos, 0, compression, 0, len(dims)) + b"".join(
        struct.pack("<4siifi", name.encode(), start, size, 0, size) for name, start, size in dims
    )


def fixture(path, frames, w=4, h=4, compression=0, expanded=False, stale=False, timestamps=None, timestamp_slots=None):
    # Each frame is a list of channels, each channel a constant or pixel array.
    channels = len(frames[0])
    xml = "<ImageDocument><Metadata><DisplaySetting><Channels>"
    for c in range(channels):
        color = "#FFFFFF" if channels == 1 else ["#00FF00", "#FF0000"][c]
        xml += f"<Channel><Low>0</Low><High>1</High><Gamma>1</Gamma><Color>{color}</Color></Channel>"
    xml += "</Channels></DisplaySetting></Metadata></ImageDocument>"
    data = bytearray(segment("ZISRAWFILE", bytes(512)))
    metadata_pos = len(data)
    data += segment("ZISRAWMETADATA", struct.pack("<II", len(xml), 0) + bytes(248) + xml.encode())
    entries = []
    for t, frame in enumerate(frames):
        for c, value in enumerate(frame):
            if len(data) % 2:
                raise AssertionError("Test fixture alignment")
            pos = len(data)
            e = entry(pos, t, c, w, h, compression, expanded)
            pixels = value if isinstance(value, list) else [value] * (w * h)
            raw = struct.pack(f"<{w*h}H", *pixels)
            body = struct.pack("<IIQ", 0, 0, len(raw)) + e
            data += segment("ZISRAWSUBBLOCK", body.ljust(256, b"\0") + raw)
            entries.append(e)
    if stale:
        # A stale subblock is deliberately absent from the active directory.
        e = entry(len(data), 0, 0, w, h)
        data += segment("ZISRAWSUBBLOCK", (struct.pack("<IIQ", 0, 0, w*h*2) + e).ljust(256, b"\0") + bytes(w*h*2))
    directory_pos = len(data)
    data += segment("ZISRAWDIRECTORY", struct.pack("<I", len(entries)) + bytes(124) + b"".join(entries))
    struct.pack_into("<ii", data, 32, 1, 0)
    struct.pack_into("<QQ", data, 84, directory_pos, metadata_pos)
    if timestamps is not None:
        # CZTIMS may reserve unused slots beyond the active time points.
        slots = timestamp_slots if timestamp_slots is not None else len(timestamps)
        values = list(timestamps) + [0.] * max(0, slots - len(timestamps))
        position = len(data)
        attachment = struct.pack("<2s10xqi16s8s80s", b"A1", position, 0, bytes(16), b"CZTIMS", b"TimeStamps")
        payload = struct.pack("<II", 8 + slots * 8, slots) + struct.pack(f"<{len(values)}d", *values)
        header = (struct.pack("<Q8x", len(payload)) + attachment).ljust(256, b"\0")
        data += segment("ZISRAWATTACH", header + payload)
        attachment_directory = len(data)
        data += segment("ZISRAWATTDIR", struct.pack("<I", 1) + bytes(252) + attachment)
        struct.pack_into("<Q", data, 104, attachment_directory)
    path.write_bytes(data)


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / "input with spaces;$.czi"
        self.output = self.root / "result with spaces;$.mkv"

    def tearDown(self):
        self.tmp.cleanup()

    def run_tool(self, *args, ok=True):
        r = subprocess.run([BIN, str(self.source), *map(str, args)], capture_output=True, text=True)
        if ok:
            self.assertEqual(r.returncode, 0, r.stderr)
        else:
            self.assertNotEqual(r.returncode, 0)
        return r

    def convert(self, *args):
        self.run_tool(self.output, "--encoder", "ffv1", *args)
        return subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(self.output),
                                        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])

    def test_exact_interpolation_and_endpoints(self):
        fixture(self.source, [[0], [65535], [0]], expanded=True, stale=True)
        raw = self.convert("--factor", 2)
        expected = b"".join(bytes([v]) * (4*4*3) for v in [0, 128, 255, 128, 0])
        self.assertEqual(raw, expected)

    def test_raw_plane_index_matches_original_16bit_pixels(self):
        values = [[list(range(16)), 12345], [65535, list(range(100, 116))]]
        fixture(self.source, values, expanded=True, stale=True, timestamps=[0., .145])
        target = self.root / "raw planes.json"
        self.run_tool("--plane-index", target)
        index = json.loads(target.read_text())
        data = self.source.read_bytes()
        self.assertEqual(index["dtype"], "<u2")
        self.assertEqual(index["source_bytes"], len(data))
        self.assertEqual((index["width"], index["height"]), (4, 4))
        for i, frame in enumerate(index["frames"]):
            self.assertEqual(frame["ordinal"], i)
            self.assertEqual(frame["acquisition_seconds"], [0., .145][i])
            for plane in frame["planes"]:
                expected = values[i][plane["channel"]]
                expected = expected if isinstance(expected, list) else [expected]*16
                self.assertEqual(list(struct.unpack_from("<16H", data, plane["offset_bytes"])), expected)
        before = target.read_bytes()
        self.run_tool("--plane-index", target, ok=False)
        self.assertEqual(target.read_bytes(), before)

    def test_channel_color_and_single_channel(self):
        fixture(self.source, [[65535, 0], [0, 65535]])
        raw = self.convert("--factor", 2)
        self.assertEqual(raw, b"".join(bytes(rgb)*16 for rgb in [(0,255,0), (128,128,0), (255,0,0)]))
        self.output = self.root / "gray.mkv"
        raw = self.convert("--factor", 1, "--channel", 1)
        self.assertEqual(raw, bytes(48) + bytes([255])*48)

    def test_spatial_box_average(self):
        fixture(self.source, [[[0, 65535]*8]])
        raw = self.convert("--downsample", 2)
        self.assertEqual(raw, bytes([128])*12)

    def test_crop_preserves_source_rows_colors_and_interpolation(self):
        green = [257*(10*y+x) for y in range(6) for x in range(8)]
        red = [257*(100+10*y+x) for y in range(6) for x in range(8)]
        fixture(self.source, [[green, red], [red, green]], w=8, h=6)
        raw = self.convert("--crop", "2,1,4,4", "--factor", 2)
        first = b"".join(bytes([red[y*8+x]//257,green[y*8+x]//257,0]) for y in range(1,5) for x in range(2,6))
        last = b"".join(bytes([green[y*8+x]//257,red[y*8+x]//257,0]) for y in range(1,5) for x in range(2,6))
        mid = bytes((a+b+1)//2 for a,b in zip(first,last))
        self.assertEqual(raw,first+mid+last)
        self.output=self.root/"crop_downsample.mkv"
        raw=self.convert("--crop","2,1,4,4","--downsample",2,"--factor",1,"--limit",1)
        expected=b"".join(bytes([106+10*y+x,6+10*y+x,0]) for y in [1,3] for x in [2,4])
        self.assertEqual(raw,expected)

    def test_crop_rejects_bad_bounds_and_records_transform(self):
        fixture(self.source,[[0],[65535]],w=8,h=6,timestamps=[0,.1])
        for crop in ["-1,0,4,4","0,0,0,4","5,1,4,4","0,4,4,4","0,0,4","0,0,4,4,","0,0,4oops,4"]:
            self.run_tool(self.output,"--crop",crop,ok=False)
            self.assertFalse(self.output.exists())
        csv=self.root/"crop_segments.csv";csv.write_text("label,start_frame,end_frame_exclusive,nominal_hz\nclip,0,2,0.5\n")
        out=self.root/"crop_clips"
        self.run_tool(out,"--segments",csv,"--crop","2,1,4,4","--encoder","ffv1","--factor",1)
        manifest=json.loads((out/"segments.json").read_text())
        self.assertEqual(manifest["crop_xywh"],[2,1,4,4])
        self.assertEqual((manifest["source_width"],manifest["source_height"]),(8,6))
        self.assertEqual((manifest["width"],manifest["height"]),(4,4))

    def test_single_frame_and_limit(self):
        fixture(self.source, [[0], [65535]])
        raw = self.convert("--limit", 1, "--factor", 6)
        self.assertEqual(raw, bytes(48))

    def test_odd_dimensions_padded_for_h264(self):
        fixture(self.source, [[0], [65535]], w=5, h=3)
        out = self.root / "odd.mp4"
        self.run_tool(out, "--encoder", "libx264", "--factor", 1)
        info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(out)]))
        self.assertEqual((info["streams"][0]["width"], info["streams"][0]["height"]), (6, 4))

    def test_motion_frame_count_and_endpoints(self):
        fixture(self.source, [[0], [65535], [0]], w=32, h=32)
        raw = self.convert("--mode", "motion", "--factor", 2)
        self.assertEqual(len(raw), 5*32*32*3)
        self.assertEqual(raw[:32*32*3], bytes(32*32*3))
        self.assertEqual(raw[-32*32*3:], bytes(32*32*3))

    def test_reject_compression_and_truncation(self):
        fixture(self.source, [[0]], compression=4)
        self.assertIn("Compressed CZI", self.run_tool("--inspect", ok=False).stderr)
        fixture(self.source, [[0]])
        self.source.write_bytes(self.source.read_bytes()[:-10])
        self.assertIn("Truncated", self.run_tool("--inspect", ok=False).stderr)

    def test_reject_missing_channel(self):
        fixture(self.source, [[0, 0], [0]])
        self.assertIn("Missing channel", self.run_tool("--inspect", ok=False).stderr)

    def test_existing_output_and_encoder_failure(self):
        fixture(self.source, [[0], [65535]])
        self.output.write_bytes(b"preserve me")
        self.run_tool(self.output, ok=False)
        self.assertEqual(self.output.read_bytes(), b"preserve me")
        self.output = self.root / "failed.mp4"
        self.run_tool(self.output, "--encoder", "libx264", "--ffmpeg", "/usr/bin/false", ok=False)
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.glob("*.partial.*")))

    def test_bad_options(self):
        fixture(self.source, [[0]])
        for args in [("--factor", 0), ("--fps", "nan"), ("--fps", "10oops"), ("--downsample", 3), ("--channel", 9)]:
            self.run_tool(self.output, *args, ok=False)

    def test_select_exact_range_without_neighbor_blending(self):
        fixture(self.source, [[0], [10000], [20000], [30000], [65535]])
        raw = self.convert("--start", 1, "--end", 4, "--factor", 2)
        # LUT conversion rounds 16-bit levels to 8-bit before interpolation.
        self.assertEqual(raw, b"".join(bytes([v]) * 48 for v in [39, 59, 78, 98, 117]))
        self.output = self.root / "limited.mkv"
        raw = self.convert("--start", 3, "--limit", 1)
        self.assertEqual(raw, bytes([117]) * 48)
        for options in [("--start", 5), ("--end", 6), ("--start", -1),
                        ("--start", 3, "--end", 3), ("--end", 4, "--limit", 2)]:
            self.run_tool(self.root / "invalid.mp4", *options, ok=False)

    def test_timestamp_attachment_and_acquisition_rate(self):
        times = [0., .15, .29, .44]
        fixture(self.source, [[0], [10000], [20000], [30000]], timestamps=times, timestamp_slots=20)
        csv = self.root / "times.csv"
        self.run_tool("--inspect", "--timestamps", csv)
        self.assertEqual([float(x.split(",")[2]) for x in csv.read_text().splitlines()[1:]], times)
        self.run_tool("--timestamps", csv, ok=False)
        raw = self.convert("--start", 1, "--end", 4, "--fps", "acquisition", "--factor", 2)
        self.assertEqual(len(raw), 5 * 48)
        info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(self.output)]))["streams"][0]
        a, b = map(int, info["r_frame_rate"].split("/"))
        self.assertAlmostEqual(a / b, 4 / .29, places=4)

    def test_invalid_or_missing_timestamps(self):
        for times in [[0, 0], [0, float("nan")], [1, .5], [0]]:
            fixture(self.source, [[0], [65535]], timestamps=times)
            self.run_tool("--inspect", ok=False)
        fixture(self.source, [[0], [65535]])
        self.run_tool(self.output, "--fps", "acquisition", ok=False)
        self.run_tool("--timestamps", self.root / "times.csv", ok=False)
        fixture(self.source, [[0]], timestamps=[0])
        self.run_tool(self.output, "--fps", "acquisition", ok=False)

    def test_batch_segments_are_independent_and_manifest_matches(self):
        fixture(self.source, [[v] for v in [0, 10000, 20000, 30000, 40000, 65535]],
                timestamps=[0, .1, .2, .3, .4, .5])
        csv = self.root / "segments.csv"
        csv.write_text("label,start_frame,end_frame_exclusive,nominal_hz\nslow,0,2,0.5\nmedium,2,4,1\nfast,4,6,2\n")
        out = self.root / "clips"
        self.run_tool(out, "--segments", csv, "--fps", "acquisition", "--encoder", "ffv1", "--factor", 2)
        report = json.loads((out / "segments.json").read_text())
        self.assertEqual(len(report["segments"]), 3)
        for item, values in zip(report["segments"], [[0, 20, 39], [78, 98, 117], [156, 206, 255]]):
            raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(out / item["video"]),
                                           "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
            self.assertEqual(raw, b"".join(bytes([v]) * 48 for v in values))
            self.assertEqual(item["video_frames"], 3)
            self.assertEqual(item["source_frames"], 2)
            self.assertAlmostEqual(item["video_fps"], 20)
        before = (out / "slow.mkv").read_bytes()
        self.run_tool(out, "--segments", csv, "--encoder", "ffv1", ok=False)
        self.assertEqual((out / "slow.mkv").read_bytes(), before)

    def test_reject_invalid_batch_before_any_video(self):
        fixture(self.source, [[0], [65535], [0], [65535]])
        csv = self.root / "segments.csv"
        for rows in ["a,0,3,0.5\nb,2,4,1", "a,0,2,0.5\nb,2,5,1", "a,0,2,0.5\na,2,4,1",
                     "../unsafe,0,2,1", "a,0,2,nan", "a,2,2,1", "a,-1,2,1"]:
            csv.write_text("label,start_frame,end_frame_exclusive,nominal_hz\n" + rows + "\n")
            out = self.root / "badclips"
            self.run_tool(out, "--segments", csv, ok=False)
            self.assertFalse(out.exists())

    def test_batch_rolls_back_on_later_encoder_failure(self):
        fixture(self.source, [[0], [65535], [0], [65535]])
        csv = self.root / "segments.csv"
        csv.write_text("label,start_frame,end_frame_exclusive,nominal_hz\na,0,2,0.5\nb,2,4,1\n")
        out = self.root / "rollback"
        shim = self.root / "ffmpeg-shim.py"
        shim.write_text("#!/usr/bin/env python3\nimport os,sys\n"
                        "if os.path.basename(sys.argv[-1]).startswith('b.partial.'): sys.exit(7)\n"
                        "os.execvp('ffmpeg',['ffmpeg',*sys.argv[1:]])\n")
        shim.chmod(0o755)
        self.run_tool(out, "--segments", csv, "--encoder", "ffv1", "--ffmpeg", shim, ok=False)
        self.assertFalse(list(out.iterdir()))


if __name__ == "__main__":
    unittest.main(verbosity=2)

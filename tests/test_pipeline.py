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


def fixture(path, frames, w=4, h=4, compression=0, expanded=False, stale=False):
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


if __name__ == "__main__":
    unittest.main(verbosity=2)

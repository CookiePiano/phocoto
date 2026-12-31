# /// script
# requires-python = ">=3.11"
# dependencies = ["av>=14", "numpy"]
# ///
"""Makes the tiny movies that the Live Photo tests use.

Run with `uv run make_movies.py` in this folder. The pictures are generated, so
the files contain nothing by others.

Every frame has one shade: frame N is 40 + 15 * N. A bright bar marks the left
edge of the stored picture, which shows whether the movie was turned.
"""

import struct
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

WIDTH, HEIGHT, FRAMES, RATE = 128, 96, 10, 30
SOUND_RATE = 44100
IDENTIFIER = "11111111-2222-3333-4444-555555555555"
CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl"}
QUARTER_TURN = struct.pack(
    ">9i", 0, 1 << 16, 0, -1 << 16, 0, 0, HEIGHT << 16, 0, 1 << 30
)


def write(path: Path, codec: str, options: dict[str, str], wide_colors: bool) -> None:
    flags = {"movflags": "use_metadata_tags+write_colr"}
    with av.open(str(path), "w", format="mov", options=flags) as movie:
        movie.metadata["com.apple.quicktime.content.identifier"] = IDENTIFIER
        video = movie.add_stream(codec, rate=RATE, options=options)
        context = video.codec_context
        context.width, context.height = WIDTH, HEIGHT
        context.pix_fmt = "yuvj420p" if wide_colors else "yuv420p"
        context.codec_tag = "hvc1" if codec == "libx265" else "avc1"
        context.color_range = 2 if wide_colors else 1
        context.color_primaries = 12 if wide_colors else 1
        context.color_trc = 1
        context.colorspace = 6 if wide_colors else 1
        sound = movie.add_stream("pcm_s16le", rate=SOUND_RATE, layout="mono")
        for number in range(FRAMES):
            frame = av.VideoFrame(WIDTH, HEIGHT, context.pix_fmt)
            for plane, value in zip(frame.planes, (40 + 15 * number, 128, 128)):
                rows = np.full((plane.height, plane.line_size), value, np.uint8)
                if value != 128:
                    rows[:, : WIDTH // 8] = 235
                plane.update(rows.tobytes())
            frame.pts, frame.time_base = number, Fraction(1, RATE)
            movie.mux(video.encode(frame))
        movie.mux(video.encode(None))
        count = SOUND_RATE * FRAMES // RATE
        samples = np.arange(count, dtype=np.int16).reshape(1, -1)
        frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
        frame.sample_rate, frame.pts = SOUND_RATE, 0
        movie.mux(sound.encode(frame))
        movie.mux(sound.encode(None))


def rewrite(data: bytes, change) -> bytes:
    """Changes boxes and corrects the sizes of those around them."""
    result, position = b"", 0
    while position + 8 <= len(data):
        size, kind = struct.unpack(">I4s", data[position : position + 8])
        content = data[position + 8 : position + size]
        if kind in CONTAINERS:
            content = rewrite(content, change)
        else:
            kind, content = change(kind, content)
        result += struct.pack(">I4s", len(content) + 8, kind) + content
        position += size
    return result


def like_a_phone(kind: bytes, content: bytes) -> tuple[bytes, bytes]:
    """Turns the video by 90 degrees and arranges the rest the way iPhones do."""
    lying = struct.pack(">II", WIDTH << 16, HEIGHT << 16)
    if kind == b"tkhd" and content[76:84] == lying:
        content = content[:40] + QUARTER_TURN + content[76:]
    if kind == b"stsd" and content[12:16] == b"sowt":
        description = struct.pack(">6xH", 1)
        description += struct.pack(">HHIHHhHI", 2, 0, 0, 3, 16, -2, 0, 1 << 16)
        description += struct.pack(">IdII", 72, SOUND_RATE, 1, 0x7F000000)
        description += struct.pack(">IIII", 16, 12, 2, 1)
        entry = struct.pack(">I4s", len(description) + 8, b"lpcm") + description
        content = content[:8] + entry
    if kind == b"udta" and content[4:8] == b"meta":
        kind, content = b"meta", content[12:]
    return kind, content


here = Path(__file__).parent
hevc = here / "live-hevc.mov"
write(
    hevc,
    "libx265",
    {"preset": "slow", "x265-params": "bframes=3:qp=12:log-level=none"},
    True,
)
hevc.write_bytes(rewrite(hevc.read_bytes(), like_a_phone))
write(
    here / "live-h264.mov", "libx264", {"preset": "slow", "bf": "3", "qp": "12"}, False
)

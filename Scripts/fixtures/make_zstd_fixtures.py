"""Writes ZSTD and .spz version 4 test fixtures for LiveSplatCore's tests.

ZSTD frames come from the reference library through Python `zstandard`
(test tool only, not part of any build). The .spz v4 files repackage the
v3 fixtures of make_spz_fixtures.py: same payload sections, each stream one
zstd frame, laid out as in nianticlabs/spz README ("File layout (version 4)").

Run: pip install zstandard && python3 Scripts/fixtures/make_zstd_fixtures.py <fixtures dir>
"""
import gzip, os, random, struct, sys
import zstandard as zstd

out = sys.argv[1]
rng = random.Random(7)


def write(name, data):
    with open(os.path.join(out, name), "wb") as f:
        f.write(data)


# Plain frames: text (Huffman literals, repeat offsets), random (raw
# literals/blocks), long runs (RLE), mixed binary larger than one block.
text = (b"LiveSplat trains gaussian splats on the iPhone. " * 40 +
        bytes(" ".join(rng.choice(["Wand", "Boden", "Tisch", "Splat", "Kachel", "Fehler", "Tiefe"]) for _ in range(3000)), "ascii"))
random_bytes = bytes(rng.getrandbits(8) for _ in range(20000))
runs = b"\x00" * 5000 + b"\x07" * 3000 + bytes(range(256)) * 20
mixed = bytearray()
for i in range(300000):
    mixed.append((i * 7 + (i >> 5)) & 0xFF if i % 1000 < 900 else rng.getrandbits(8))
mixed = bytes(mixed)
cases = {"text": text, "random": random_bytes, "runs": runs, "mixed": mixed, "empty": b""}
for name, raw in cases.items():
    write(f"zstd_{name}.raw", raw)
    for level in (1, 3, 19):
        write(f"zstd_{name}_l{level}.zst", zstd.ZstdCompressor(level=level, write_checksum=True).compress(raw))
# Without content size in the header, and two frames plus a skippable frame.
write("zstd_text_nosize.zst", zstd.ZstdCompressor(level=3, write_content_size=False).compress(text))
two = zstd.ZstdCompressor(level=3).compress(text) + struct.pack("<II", 0x184D2A53, 5) + b"skip!" + zstd.ZstdCompressor(level=3).compress(runs)
write("zstd_two_frames.zst", two)
write("zstd_two_frames.raw", text + runs)


def v4_from_v3(v3_name, v4_name):
    payload = gzip.decompress(open(os.path.join(out, v3_name), "rb").read())
    magic, version, n, degree, frac, flags, _ = struct.unpack("<IIIBBBB", payload[:16])
    assert version == 3
    sh = {0: 0, 1: 3, 2: 8, 3: 15, 4: 24}[degree] * 3
    sizes = [n * 9, n, n * 3, n * 3, n * 4, n * sh]
    streams, p = [], 16
    for s in sizes:
        streams.append(payload[p:p + s])
        p += s
    assert p == len(payload)
    streams = [s for s in streams if s]
    frames = [zstd.ZstdCompressor(level=3).compress(s) for s in streams]
    header = struct.pack("<IIIBBBBI", 0x5053474E, 4, n, degree, frac, flags, len(frames), 32) + bytes(12)
    toc = b"".join(struct.pack("<QQ", len(f), len(s)) for f, s in zip(frames, streams))
    write(v4_name, header + toc + b"".join(frames))


v4_from_v3("v3_sh1.spz", "v4_sh1.spz")
v4_from_v3("v3_sh3.spz", "v4_sh3.spz")

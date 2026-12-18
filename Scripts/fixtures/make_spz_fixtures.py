"""Writes .spz and gzip test fixtures for LiveSplatCore's tests.

The packer below is a second, independent implementation of the spz format
(Python, written from nianticlabs/spz src/cc/load-spz.cc), so the Swift reader
is not only tested against itself. gzip comes from Python's zlib.

Run: python3 Scripts/fixtures/make_spz_fixtures.py <output dir>
"""
import gzip, json, math, os, random, struct, sys, zlib

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = random.Random(42)
SQRT1_2 = 0.7071067811865476


def to_u8(x):
    return max(0, min(255, int(round(x))))


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def normalize(q):
    n = math.sqrt(sum(v * v for v in q))
    return [v / n for v in q]


def pack_first_three(q):  # q = (x, y, z, w)
    q = normalize(q)
    if q[3] < 0:
        q = [-v for v in q]
    return bytes(to_u8(v * 127.5 + 127.5) for v in q[:3])


def pack_smallest_three(q):
    q = normalize(q)
    largest = max(range(4), key=lambda i: abs(q[i]))
    negate = q[largest] < 0
    comp = largest
    for i in range(4):
        if i != largest:
            negbit = int((q[i] < 0) != negate)
            mag = int(511 * (abs(q[i]) / SQRT1_2) + 0.5)
            comp = (comp << 10) | (negbit << 9) | mag
    return struct.pack('<I', comp & 0xFFFFFFFF)


def make_cloud(n, degree):
    dim = (degree + 1) ** 2 - 1
    pts = []
    for _ in range(n):
        pts.append({
            'position': [rng.uniform(-3, 3) for _ in range(3)],
            'log_scale': [rng.uniform(-6, -1) for _ in range(3)],
            'rotation': normalize([rng.gauss(0, 1) for _ in range(4)]),
            'logit_opacity': rng.uniform(-4, 4),
            'dc': [rng.uniform(-1.5, 1.5) for _ in range(3)],
            'rest': [rng.uniform(-0.9, 0.9) for _ in range(dim * 3)],  # coeff-major, color inner
        })
    return pts


def pack(points, version, degree, fractional_bits=12, flags=0):
    n = len(points)
    head = struct.pack('<IIIBBBB', 0x5053474E, version, n, degree, fractional_bits, flags, 0)
    pos = bytearray(); alpha = bytearray(); col = bytearray(); sca = bytearray(); rot = bytearray(); sh = bytearray()
    for p in points:
        for v in p['position']:
            fixed = int(round(v * (1 << fractional_bits)))
            pos += struct.pack('<i', fixed)[:3]
        alpha.append(to_u8(sigmoid(p['logit_opacity']) * 255))
        col += bytes(to_u8(c * (0.15 * 255) + 0.5 * 255) for c in p['dc'])
        sca += bytes(to_u8((s + 10) * 16) for s in p['log_scale'])
        rot += pack_smallest_three(p['rotation']) if version >= 3 else pack_first_three(p['rotation'])
        sh += bytes(to_u8(v * 128 + 128) for v in p['rest'])
    return head + pos + alpha + col + sca + rot + sh


def expected(points, version):
    """Values the reader must produce (quantized, per the reference unpack)."""
    res = []
    for p in points:
        q = normalize(p['rotation'])
        if version < 3 and q[3] < 0:
            q = [-v for v in q]
        res.append({
            'position': [round(v * 4096) / 4096 for v in p['position']],
            'log_scale': [to_u8((s + 10) * 16) / 16 - 10 for s in p['log_scale']],
            'rotation_abs_dot_target': q,
            'opacity': to_u8(sigmoid(p['logit_opacity']) * 255) / 255,
            'dc': [(to_u8(c * 0.15 * 255 + 127.5) / 255 - 0.5) / 0.15 for c in p['dc']],
            'rest': [(to_u8(v * 128 + 128) - 128) / 128 for v in p['rest']],
        })
    return res


cases = {}
for name, version, degree, n in [('v3_sh1', 3, 1, 40), ('v2_sh0', 2, 0, 25), ('v3_sh3', 3, 3, 12)]:
    pts = make_cloud(n, degree)
    raw = pack(pts, version, degree)
    with open(os.path.join(out, f'{name}.spz'), 'wb') as f:
        f.write(gzip.compress(raw, mtime=0))
    cases[name] = {'version': version, 'degree': degree, 'count': n, 'points': expected(pts, version)}
with open(os.path.join(out, 'spz_expected.json'), 'w') as f:
    json.dump(cases, f)

# Inflate fixtures: (name, data) compressed at several levels; Swift compares with the .raw file.
random_bytes = bytes(rng.getrandbits(8) for _ in range(70000))
text = (b'LiveSplat ' * 5000) + bytes(range(256)) * 40
for name, data, level in [('random_l0', random_bytes, 0), ('random_l6', random_bytes, 6),
                          ('text_l9', text, 9), ('text_l1', text, 1), ('empty', b'', 6)]:
    with open(os.path.join(out, f'inflate_{name}.gz'), 'wb') as f:
        f.write(gzip.compress(data, compresslevel=level, mtime=0))
    if not name.startswith('random'):  # random data is checked through the gzip CRC32 only
        with open(os.path.join(out, f'inflate_{name}.raw'), 'wb') as f:
            f.write(data)
# Two gzip members back to back, and a member with FNAME/FCOMMENT/FEXTRA fields.
with open(os.path.join(out, 'inflate_multi.gz'), 'wb') as f:
    f.write(gzip.compress(b'first part ', mtime=0) + gzip.compress(b'second part', mtime=0))
with open(os.path.join(out, 'inflate_multi.raw'), 'wb') as f:
    f.write(b'first part second part')
body = zlib.compressobj(6, zlib.DEFLATED, -15)
payload = body.compress(text[:3000]) + body.flush()
hdr = bytes([0x1F, 0x8B, 8, 0x04 | 0x08 | 0x10, 0, 0, 0, 0, 0, 3]) + struct.pack('<H', 4) + b'abcd' + b'name.bin\0' + b'a comment\0'
with open(os.path.join(out, 'inflate_fields.gz'), 'wb') as f:
    f.write(hdr + payload + struct.pack('<II', zlib.crc32(text[:3000]), 3000))
with open(os.path.join(out, 'inflate_fields.raw'), 'wb') as f:
    f.write(text[:3000])
print('fixtures written to', out)

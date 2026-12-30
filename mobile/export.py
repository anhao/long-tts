"""Export a long-tts PyTorch checkpoint to a self-contained ARM64 voice file."""

import argparse
import io
import re
from pathlib import Path
import struct
import sys
import zlib

import numpy as np
import torch
from pypinyin.constants import PINYIN_DICT, PHRASES_DICT
from pypinyin.contrib.tone_convert import to_tone3

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from render import Speaker

# V10A keeps the original FP16 wire format for existing apps.
MAGIC = {32: b"LTF4", 16: b"V10A", 8: b"LTQ8", 4: b"LTQ4"}


def lexicon(vocab):
    lex = dict(zip(vocab, range(len(vocab))))

    def code(s):
        v = to_tone3(s, neutral_tone_with_five=True)
        if v[:-1] == "n" and "n" not in lex:
            v = "e" + v
        if not v[:-1] in lex or not v[-1].isdigit():
            return 0
        return lex[v[:-1]] * 8 + int(v[-1])

    lut = np.zeros(0xA000 - 0x4E00, dtype="<u2")
    for n, s in PINYIN_DICT.items():
        if 0x4E00 <= n < 0xA000:
            lut[n - 0x4E00] = code(s.split(",")[0])
    items = []
    for k, py in PHRASES_DICT.items():
        if not re.fullmatch("[\u4e00-\u9fff]{2,12}", k) or len(k) != len(py):
            continue
        values = [code(p[0]) for p in py]
        if not all(values):
            continue
        # Preserve phrase precedence even when a contained shorter phrase differs.
        if len(k) == 2 and values == [lut[ord(c) - 0x4E00] for c in k]:
            continue
        items.append(
            struct.pack("<H", len(k))
            + k.encode("utf-16le")
            + np.array(values, dtype="<u2").tobytes()
        )
    return (
        lut.tobytes()
        + struct.pack("<I", len(items))
        + b"".join(items)
        + struct.pack("<I", 0)
    )


def convert(source, target):
    if source.resolve() == target.resolve():
        raise ValueError("Pick a separate output file")
    c = torch.load(source, map_location="cpu", weights_only=True)
    bits = c["bits"]
    if bits not in MAGIC or len(c["vocab"]) != 461:
        raise ValueError("Expected a long-tts 1.0 checkpoint")
    v = c["vocab"]
    net = Speaker(source).net
    originals = {id(t): c["model"][name] for name, t in net.named_parameters()}
    b = io.BytesIO()

    def put(x, dtype="<f2"):
        b.write(np.asarray(x, dtype=dtype).tobytes())

    def pack(x):
        b.write(struct.pack("<I", x))

    def matrix(t, linear=True):
        # Keep the checkpoint's exact packed codes and per-group scales.
        # The runtime reorders quantized tensors into 16-column panels.
        if bits in (4, 8):
            item = originals[id(t)]
            if torch.is_tensor(item):
                pack(0)
            else:
                codes, scales, shape = item
                group = 32 if bits == 4 else 128
                groups = (t.numel() + group - 1) // group
                if (
                    list(t.shape) != list(shape)
                    or scales.numel() != groups
                    or codes.numel() != groups * group * bits // 8
                ):
                    raise ValueError("Inconsistent quantization metadata")
                pack(group)
                put(scales)
                b.write(codes.contiguous().numpy().tobytes())
                return
        w = t.detach().numpy()
        if linear:
            if w.ndim == 3:
                w = w.transpose(0, 2, 1).reshape(len(w), -1)
            a, k = w.shape
            w = (
                np.pad(w, ((0, (-a) % 16), (0, 0)))
                .reshape(-1, 16, k)
                .transpose(0, 2, 1)
            )
        put(w, "<f4" if bits == 32 else "<f2")

    b.write(MAGIC[bits])
    pack(len(v))
    lex = zlib.compress(lexicon(v), 9)
    pack(len(lex))
    pack(len(zlib.decompress(lex)))
    b.write(lex)
    chars = np.zeros(0xA000 - 0x4E00, np.uint16)
    for t, i in c["lex"].items():
        if len(t) == 1 and 0x4E00 <= ord(t) < 0xA000:
            chars[ord(t) - 0x4E00] = i
    put(chars, "<u2")

    def dense(m):
        matrix(m.weight)
        a = len(m.weight)
        p = (-a) % 16
        put(
            np.pad(
                m.bias.detach().numpy() if m.bias is not None else np.zeros(a), (0, p)
            ),
            "<f4",
        )

    def norm(m):
        put(m.weight.detach(), "<f4")
        put(m.bias.detach(), "<f4")

    def stack(m):
        for bl in m.blocks:
            norm(bl.norm1)
            dense(bl.attention.qkv)
            dense(bl.attention.out)
            norm(bl.norm2)
            put(bl.depthwise.weight.detach()[:, 0].T, "<f4")
            put(bl.depthwise.bias.detach(), "<f4")
            dense(bl.expand)
            dense(bl.project)
        norm(m.norm)

    with torch.inference_mode():
        a, g = net.parts.T
        put(net.syllable.weight + 0.65 * (net.initial(a) + net.final(g)), "<f4")
        put(net.tone.weight * 0.64, "<f4")
        put(net.mark.weight, "<f4")
        matrix(net.char[0].weight, linear=False)
        dense(net.char[1])
        dense(net.ctx)
        put(net.expression.weight.T + net.strength(torch.zeros(1, 4)), "<f4")
        stack(net.text)
        m = net.duration
        dense(m.conv1)
        norm(m.norm1)
        dense(m.conv2)
        norm(m.norm2)
        dense(m.out)
        dense(net.position)
        stack(net.prosody)
        dense(net.trace)
        dense(net.condition)
        stack(net.sound)
        dense(net.source.harmonic)
        dense(net.source.noise)
        db = np.interp(
            np.linspace(0, 12000, 257),
            [0, 900, 1600, 2300, 3700, 6200, 8200, 12000],
            [0, 0, 0.45, 1.65, 1.85, 1.25, 0.15, 0],
        )
        taps = np.fft.fftshift(np.fft.irfft(10 ** (db / 20)))[245:268] * np.hanning(23)
        put(taps / taps.sum(), "<f4")
    blob = b.getvalue()
    pack(zlib.crc32(blob))
    blob = b.getvalue()

    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_bytes(blob)
    print(f"{target.name}   {len(blob):,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", type=Path, help="One of FP32.pt, FP16.pt, INT8.pt or INT4.pt"
    )
    parser.add_argument("output", type=Path, help="Destination .bin path")
    args = parser.parse_args()
    torch.set_num_threads(1)
    convert(args.checkpoint, args.output)

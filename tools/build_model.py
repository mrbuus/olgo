"""Turn the multilingual-e5-small ONNX file into the compact file Olgo embeds.

The weights come from the npm package `dsh-plugin-discover-model` (see MODEL.md
for the exact version, hash and licence). Two things change here:

* the vocabulary shrinks from 250,037 pieces to those that English, Mongolian and
  source code really use, because the embedding table is 80% of the original file;
* the ONNX graph is dropped. src/model.rs runs the network, so only tensors remain.

    python tools/build_model.py PACKAGE_DIR MN_WIKI SIMPLE_WIKI CODE_DIR model/e5-mn-en.bin
"""

from __future__ import annotations

import json
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from tokenizers import Tokenizer
from wikipedia import articles

LAYERS = 12
SPECIAL = 4  # <s> <pad> </s> <unk>
CODE = {
    ".py",
    ".rs",
    ".js",
    ".ts",
    ".c",
    ".h",
    ".go",
    ".java",
    ".toml",
    ".json",
    ".md",
    ".sh",
}


def kept_script(piece: str) -> bool:
    """Latin, Cyrillic, digits and punctuation: enough to spell any word we target."""
    return all(ord(c) < 0x250 or 0x400 <= ord(c) < 0x530 or 0x2010 <= ord(c) < 0x2050
               or c == "\u2581" for c in piece)  # fmt: skip


def count_pieces(tokenizer: Tokenizer, sources: list[list[str]]) -> Counter:
    counts: Counter = Counter()
    for texts in sources:
        for i in range(0, len(texts), 1000):
            for enc in tokenizer.encode_batch(
                texts[i : i + 1000], add_special_tokens=False
            ):
                counts.update(enc.ids)
    return counts


def main() -> None:
    package, mn, simple, code, out = map(Path, sys.argv[1:])
    tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))
    vocab = json.loads((package / "tokenizer.json").read_text())["model"]["vocab"]

    english = [t for i, (_, t) in enumerate(articles(simple)) if i < 30_000]
    source = [
        p.read_text("utf-8", "ignore")[:50_000]
        for p in sorted(code.rglob("*"))
        if p.suffix in CODE and p.is_file()
    ][:3000]
    counts = count_pieces(tokenizer, [[t for _, t in articles(mn)], english, source])
    keep = [
        i
        for i, (piece, _) in enumerate(vocab)
        if i < SPECIAL
        or (
            piece != "<mask>"
            and kept_script(piece)
            and (counts[i] >= 5 or len(piece) == 1)
        )
    ]
    covered = sum(counts[i] for i in keep) / counts.total()
    print(
        f"{len(keep):,} of {len(vocab):,} pieces kept, {covered:.2%} of corpus tokens"
    )

    graph = onnx.load(package / "model_quantized.onnx").graph
    init = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    linear = {n.name: n.input for n in graph.node if n.op_type == "MatMulInteger"}

    tensors: list[tuple[str, np.ndarray, float]] = []

    def quantized(name: str, base: str) -> None:
        """An int8 matrix with one scale per output column."""
        if init[f"{base}_zero_point"].any():
            raise ValueError(f"{base} is not symmetric")
        tensors.append((f"{name}.w", init[f"{base}_quantized"], 0.0))
        plain(f"{name}.s", init[f"{base}_scale"])

    def plain(name: str, value: np.ndarray) -> None:
        tensors.append((name, value.astype("<f4"), 0.0))

    def table(base: str) -> np.ndarray:
        q = init[f"{base}_quantized"].astype(np.float32)
        return (q - float(init[f"{base}_zero_point"])) * float(init[f"{base}_scale"])

    # The word table keeps its exact uint8 codes, shifted by 128, plus a zero point.
    word = "embeddings.word_embeddings.weight"
    zero = int(init[f"{word}_zero_point"]) - 128
    codes = (init[f"{word}_quantized"][keep].astype(np.int16) - 128).astype(np.int8)
    tensors.append(("word", codes, float(init[f"{word}_scale"])))
    position = table("embeddings.position_embeddings.weight")
    plain("position", position + table("embeddings.token_type_embeddings.weight")[0])
    plain("norm.w", init["embeddings.LayerNorm.weight"])
    plain("norm.b", init["embeddings.LayerNorm.bias"])
    parts = {
        "q": "attention.self.query", "k": "attention.self.key", "v": "attention.self.value",
        "o": "attention.output.dense", "up": "intermediate.dense", "down": "output.dense",
    }  # fmt: skip
    for n in range(LAYERS):
        prefix = f"encoder.layer.{n}."
        for short, long in parts.items():
            node = f"/encoder/layer.{n}/{long.replace('.', '/')}/MatMul_quant"
            quantized(f"{n}.{short}", linear[node][1].removesuffix("_quantized"))
            plain(f"{n}.{short}.b", init[f"{prefix}{long}.bias"])
        for short, long in {"n1": "attention.output", "n2": "output"}.items():
            plain(f"{n}.{short}.w", init[f"{prefix}{long}.LayerNorm.weight"])
            plain(f"{n}.{short}.b", init[f"{prefix}{long}.LayerNorm.bias"])

    index, blob = [], bytearray()
    for name, value, scale in tensors:
        blob.extend(b"\0" * (-len(blob) % 4))
        index.append({"name": name, "shape": value.shape, "i8": value.dtype == np.int8,
                      "scale": scale, "at": len(blob)})  # fmt: skip
        blob += value.tobytes()
    header = json.dumps(
        {"word_zero": zero, "pieces": [vocab[i] for i in keep], "tensors": index},
        ensure_ascii=False, separators=(",", ":"),
    ).encode()  # fmt: skip
    out.write_bytes(b"OLGOMDL1" + struct.pack("<I", len(header)) + header + blob)
    print(f"{out}: {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

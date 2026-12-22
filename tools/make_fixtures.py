"""Reference outputs for tests/encoder.rs, from the original ONNX model and tokenizer.

python tools/make_fixtures.py PACKAGE_DIR model/e5-mn-en.bin tests/data/encoder.json
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

TEXTS = [
    "query: how do I repair a bicycle tyre",
    "query: Монгол улсын нийслэл хаана байдаг вэ",
    "query: өвлийн хувцас",
    "passage: Улаанбаатар бол Монгол Улсын нийслэл бөгөөд улс төр, эдийн засгийн төв юм.",
    "passage: A flat tyre is mended by finding the hole in the inner tube and gluing a patch.",
    "passage: def parse_header(line: str) -> tuple[str, str]:\n    name, _, value = line.partition(':')",
    "passage: ﬁnance １２３   tabs\tand\nnew lines…  «ишлэл» – №5",
    "query: ү",
    "passage: " + " ".join(["Гэр бүлийн амралтын өдрийн төлөвлөгөө."] * 12),
]


def main() -> None:
    package, model, out = map(Path, sys.argv[1:])
    raw = model.read_bytes()
    (size,) = struct.unpack("<I", raw[8:12])
    pieces = json.loads(raw[12 : 12 + size])["pieces"]
    # The original tokenizer restricted to the kept pieces, so that the ids are ours.
    spec = json.loads((package / "tokenizer.json").read_text())
    full = {piece: i for i, (piece, _) in enumerate(spec["model"]["vocab"])}
    spec["model"]["vocab"] = pieces
    spec["added_tokens"] = [t for t in spec["added_tokens"] if t["content"] != "<mask>"]
    tokenizer = Tokenizer.from_str(json.dumps(spec))
    session = ort.InferenceSession(package / "model_quantized.onnx")

    rows = []
    for text in TEXTS:
        ids = tokenizer.encode(text).ids
        original = np.array([[full[pieces[i][0]] for i in ids]])
        ones = np.ones_like(original)
        feeds = {
            "input_ids": original,
            "attention_mask": ones,
            "token_type_ids": 0 * ones,
        }
        vector = session.run(None, feeds)[0][0].mean(0)
        vector /= np.linalg.norm(vector)
        rows.append(
            {"text": text, "ids": ids, "vector": [round(float(v), 5) for v in vector]}
        )
    out.write_text(json.dumps(rows, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Read the Wikipedia dumps that TensorFlow Datasets publishes, without TensorFlow."""

from __future__ import annotations

import struct
from collections.abc import Iterator
from pathlib import Path

BASE = "https://storage.googleapis.com/tfds-data/datasets/wikipedia"
MONGOLIAN = f"{BASE}/20230601.mn/1.0.0/wikipedia-train.tfrecord-00000-of-00001"
SIMPLE_ENGLISH = f"{BASE}/20230601.simple/1.0.0/wikipedia-train.tfrecord-00000-of-00004"


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = buf[i]
        i += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            return value, i


def _fields(buf: bytes) -> Iterator[bytes]:
    """Payloads of a protobuf message that has only length-delimited fields."""
    i = 0
    while i < len(buf):
        key, i = _varint(buf, i)
        if key & 7 != 2:
            raise ValueError("unexpected protobuf wire type")
        size, i = _varint(buf, i)
        yield buf[i : i + size]
        i += size


def articles(path: Path) -> Iterator[tuple[str, str]]:
    """Yield (title, text)."""
    with path.open("rb") as f:
        while header := f.read(12):
            (size,) = struct.unpack("<Q", header[:8])
            example = f.read(size)
            f.read(4)
            row = {}
            (features,) = _fields(example)
            for entry in _fields(features):
                key, feature = _fields(entry)
                (values,) = _fields(feature)
                row[key.decode()] = next(_fields(values)).decode()
            yield row["title"], row["text"]

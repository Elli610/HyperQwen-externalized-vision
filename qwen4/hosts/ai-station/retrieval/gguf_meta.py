"""Prints what llama-server reads from a retrieval GGUF, and fails unless it holds what EXPECT asks for.

Run in the convert image (gguf-py of the same llama.cpp commit):

    python gguf_meta.py MODEL.gguf [key=value ...]     # keys without the architecture prefix

A value of a list is written with commas: classifier.output_labels=yes,no
"""

import sys
from typing import Any

from gguf import GGUFReader

SHOW = ["embedding_length", "context_length", "pooling_type", "classifier.output_labels"]


def value(reader: GGUFReader, key: str) -> Any:
    field = reader.fields.get(key)
    return None if field is None else field.contents()


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    reader = GGUFReader(sys.argv[1])
    arch = value(reader, "general.architecture")
    print(f"general.architecture = {arch}")
    print(f"general.file_type = {value(reader, 'general.file_type')}")
    for key in SHOW:
        print(f"{arch}.{key} = {value(reader, f'{arch}.{key}')}")
    failed = []
    for expect in sys.argv[2:]:
        key, want = expect.split("=", 1)
        got = value(reader, f"{arch}.{key}")
        text = ",".join(map(str, got)) if isinstance(got, list) else str(got)
        if text != want:
            failed.append(f"{arch}.{key} is {text}, not {want}")
    if failed:
        sys.exit("[gguf_meta] " + "; ".join(failed))


if __name__ == "__main__":
    main()

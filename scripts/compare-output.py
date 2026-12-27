#!/usr/bin/env python3
import argparse
from itertools import zip_longest
from pathlib import Path

TEXT = {".txt", ".tsv", ".csv"}


def files(root, text_only):
    return {
        path.relative_to(root)
        for path in root.rglob("*")
        if path.is_file() and (not text_only or path.suffix.lower() in TEXT)
    }


def difference(ref, actual):
    with ref.open("rb") as a, actual.open("rb") as b:
        if ref.suffix.lower() in TEXT:
            for line, (left, right) in enumerate(zip_longest(a, b), 1):
                if left == right:
                    continue
                if left is None or right is None:
                    return f"line {line}, unexpected end of {'reference' if left is None else 'output'}"
                # keep the line ending so crlf and missing final newlines are visible
                sep = b"," if ref.suffix.lower() == ".csv" else b"\t"
                for col, (x, y) in enumerate(zip_longest(left.split(sep), right.split(sep)), 1):
                    if x != y:
                        return f"line {line}, column {col}, expected {x!r}, got {y!r}"
        else:
            offset = 0
            while True:
                left, right = a.read(65536), b.read(65536)
                if left != right:
                    i = next(i for i, (x, y) in enumerate(zip_longest(left, right)) if x != y)
                    return f"byte {offset + i}"
                if not left:
                    break
                offset += len(left)


def main():
    parser = argparse.ArgumentParser(description="compare analysis outputs byte for byte")
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--text-only", action="store_true", help="compare only txt, tsv and csv files")
    args = parser.parse_args()
    for root in (args.reference, args.output):
        if not root.is_dir():
            parser.error(f"missing directory {root}")
    expected = files(args.reference, args.text_only)
    actual = files(args.output, args.text_only)
    if not expected:
        parser.error("no reference files")
    failed = expected != actual
    for path in sorted(expected - actual):
        print("missing", path)
    for path in sorted(actual - expected):
        print("extra", path)
    for path in sorted(expected & actual):
        detail = difference(args.reference / path, args.output / path)
        if detail:
            failed = True
            print(path, detail)
    if not failed:
        print(f"{len(expected)} files match exactly")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())

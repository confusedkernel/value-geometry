"""Split a value's persona extraction CSVs into two halves by question, for split-half reliability.

The fork's extraction CSVs (``<value>_{pos,neg}_instruct.csv``) carry ``question_id`` =
``<value>_<question index>_<pos|neg>_<instruction index>``. Half 0 keeps even question
indices, half 1 odd ones; pos and neg are split with the same rule, so their row
pairing (which ``generate_vec.get_persona_effective`` relies on) is preserved.

Usage (inside a Slurm job):
    python crossling/persona_split_half.py --csv-dir <extract dir> --value <v> --out-root <dir>
writes <out-root>_half0/<v>_{pos,neg}_instruct.csv and <out-root>_half1/...
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def question_index(qid: str) -> int:
    return int(str(qid).rsplit("_", 3)[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", type=Path, required=True)
    ap.add_argument("--value", required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    args = ap.parse_args()

    frames = {p: pd.read_csv(args.csv_dir / f"{args.value}_{p}_instruct.csv") for p in ("pos", "neg")}
    if len(frames["pos"]) != len(frames["neg"]):
        raise SystemExit(f"{args.value}: pos/neg row counts differ")
    qi = {p: df["question_id"].map(question_index) for p, df in frames.items()}
    if not (qi["pos"].values == qi["neg"].values).all():
        raise SystemExit(f"{args.value}: pos/neg rows are not aligned by question")
    for half in (0, 1):
        out = Path(f"{args.out_root}_half{half}")
        out.mkdir(parents=True, exist_ok=True)
        for p, df in frames.items():
            part = df[(qi[p] % 2) == half]
            part.to_csv(out / f"{args.value}_{p}_instruct.csv", index=False)
        print(f"{args.value} half{half}: {int(((qi['pos'] % 2) == half).sum())} rows per polarity")


if __name__ == "__main__":
    main()

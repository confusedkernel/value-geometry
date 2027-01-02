"""Expand transfer/runs.yaml into runs, and hand their settings to the shell scripts.

    python transfer/common/registry.py list                 # every run, its data and evals
    python transfer/common/registry.py expand e3 e5         # group or run names -> run names
    python transfer/common/registry.py shell e3_wildchat    # settings as shell assignments
    python transfer/common/registry.py datasets e3 e5       # datasets those runs need
    python transfer/common/registry.py train-config <run> --out DIR   # 2-GPU TRL config
"""

from __future__ import annotations

import argparse
import json
import shlex
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RUNS_YAML = ROOT / "transfer" / "runs.yaml"
RECIPE = ROOT / "crossling" / "slurm" / "sft3_train_2gpu.yaml"
FSDP = ROOT / "crossling" / "slurm" / "fsdp_2gpu.json"
EVALS = ("en", "zhtw", "probe_en", "probe_zhtw")


@dataclass(frozen=True)
class Run:
    name: str
    group: str
    exp: str
    base: str
    hf: str
    mtag: str
    layer: str
    data: str
    seed: int
    evals: tuple[str, ...]

    @property
    def value(self) -> str | None:
        """The trained value, or None for the base and generic models."""
        kind, *rest = self.data.split(":")
        return rest[0] if kind in ("value", "mix", "genmix") else None

    @property
    def data_id(self) -> str:
        return self.data.replace(":", "__")


def load_runs(path: Path = RUNS_YAML) -> dict[str, Run]:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    runs: dict[str, Run] = {}
    for group, g in cfg["groups"].items():
        unknown = set(g["evals"]) - set(EVALS)
        if unknown:
            raise ValueError(f"{group}: unknown evals {sorted(unknown)}")
        for v in g.get("values", [None]):
            name = group if v is None else f"{group}_{v}"
            if name in runs:
                raise ValueError(f"duplicate run name {name}")
            runs[name] = Run(name=name, group=group, exp=g["exp"], base=g["base"],
                             data=g["data"].format(v=v), seed=g.get("seed", 42),
                             evals=tuple(g["evals"]), **cfg["bases"][g["base"]])
    return runs


def expand(names: list[str], runs: dict[str, Run]) -> list[Run]:
    """Run names and/or group names -> runs, in order, without repeats."""
    out: dict[str, Run] = {}
    for n in names:
        hit = [runs[n]] if n in runs else [r for r in runs.values() if r.group == n]
        if not hit:
            raise SystemExit(f"unknown run or group {n!r}; groups: {sorted({r.group for r in runs.values()})}")
        out.update({r.name: r for r in hit})
    return list(out.values())


def train_config(run: Run, out: Path) -> Path:
    """The full run's 2-GPU recipe, changed only in seed and FSDP layer class."""
    out.mkdir(parents=True, exist_ok=True)
    fsdp = json.loads(FSDP.read_text(encoding="utf-8"))
    fsdp["transformer_layer_cls_to_wrap"] = [run.layer]
    (out / "fsdp.json").write_text(json.dumps(fsdp, indent=2), encoding="utf-8")
    cfg = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    cfg["fsdp_config"] = (out / "fsdp.json").as_posix()
    cfg["seed"] = run.seed
    # YAML 1.1 reads "1.0e-5" but not "1e-05" as a float, and PyYAML dumps the latter.
    cfg["learning_rate"] = "@LR@"
    text = yaml.safe_dump(cfg, sort_keys=False).replace("'@LR@'", "1.0e-05")
    (out / "train.yaml").write_text(text, encoding="utf-8")
    return out / "train.yaml"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "expand", "shell", "datasets", "train-config"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    runs = load_runs()
    if a.cmd == "list":
        for r in runs.values():
            print(f"{r.name:50s} {r.data:48s} seed {r.seed}  {','.join(r.evals)}")
        return
    sel = expand(a.names, runs)
    if a.cmd == "expand":
        print("\n".join(r.name for r in sel))
    elif a.cmd == "datasets":
        print("\n".join(dict.fromkeys(r.data for r in sel if r.data != "none")))
    elif a.cmd == "shell":
        r, = sel
        for k, v in {"EXP": r.exp, "BASE": r.hf, "MTAG": r.mtag, "BASE_KEY": r.base, "DATA": r.data,
                     "DATA_ID": r.data_id, "EVALS": " ".join(r.evals)}.items():
            print(f"{k}={shlex.quote(v)}")
    else:
        r, = sel
        print(train_config(r, a.out))


if __name__ == "__main__":
    main()

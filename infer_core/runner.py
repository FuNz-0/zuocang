#!/usr/bin/env python3
"""Small subprocess/path helpers for the concise inference pipeline."""
from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path
from typing import Iterable, Mapping, Sequence


def require_file(path: Path) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def require_dir(path: Path) -> Path:
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


def refuse_existing(paths: Iterable[Path]) -> None:
    existing = [str(Path(p)) for p in paths if Path(p).exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing outputs: " + ", ".join(existing))


def base_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    })
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(key, None)
    if extra:
        env.update({k: str(v) for k, v in extra.items() if v is not None})
    return env


def run_cmd(name: str, cmd: Sequence[str], *, cwd: Path, env: Mapping[str, str] | None = None) -> None:
    pretty = " ".join(shlex.quote(str(x)) for x in cmd)
    print(f"\n===== {name} =====")
    print(pretty)
    subprocess.run([str(x) for x in cmd], cwd=str(cwd), env=dict(env) if env else None, check=True)

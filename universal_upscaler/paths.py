"""Diretórios do aplicativo e localização das ferramentas externas (FFmpeg)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

APP_NAME = "UniversalUpscaler"


def app_dir() -> Path:
    """%LOCALAPPDATA%\\UniversalUpscaler (sobrescrevível por UU_HOME)."""
    override = os.environ.get("UU_HOME")
    if override:
        base = Path(override)
    else:
        local = os.environ.get("LOCALAPPDATA")
        base = Path(local) / APP_NAME if local else Path.home() / f".{APP_NAME.lower()}"
    base.mkdir(parents=True, exist_ok=True)
    return base


def models_dir() -> Path:
    p = app_dir() / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def trt_cache_dir() -> Path:
    p = app_dir() / "tensorrt"
    p.mkdir(parents=True, exist_ok=True)
    return p


def logs_dir() -> Path:
    p = app_dir() / "logs"
    p.mkdir(parents=True, exist_ok=True)
    return p


#: Flags de criação de processo: sem janela de console piscando quando rodando pela GUI.
CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


def _candidates(exe: str) -> list[Path]:
    name = exe + (".exe" if sys.platform == "win32" else "")
    roots = [
        Path(__file__).resolve().parent.parent / "ffmpeg" / "bin",
        app_dir() / "ffmpeg" / "bin",
    ]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        # Atalhos criados pelo `winget install Gyan.FFmpeg`
        roots.append(Path(local) / "Microsoft" / "WinGet" / "Links")
    return [r / name for r in roots]


@lru_cache(maxsize=None)
def find_tool(exe: str) -> str:
    env = os.environ.get(f"UU_{exe.upper()}")
    if env and Path(env).is_file():
        return env
    for c in _candidates(exe):
        if c.is_file():
            return str(c)
    found = shutil.which(exe)
    if found:
        return found
    raise FileNotFoundError(
        f"{exe} não encontrado. Instale com:  winget install --id Gyan.FFmpeg -e  "
        "(ou execute install.bat novamente)."
    )


def ffmpeg() -> str:
    return find_tool("ffmpeg")


def ffprobe() -> str:
    return find_tool("ffprobe")


@lru_cache(maxsize=None)
def available_encoders() -> frozenset[str]:
    out = subprocess.run(
        [ffmpeg(), "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        creationflags=CREATE_NO_WINDOW,
        check=False,
    ).stdout
    names = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("V"):
            names.add(parts[1])
    return frozenset(names)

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


class ToolNotFoundError(FileNotFoundError):
    """FFmpeg/FFprobe ausente (pode ser baixado com download_ffmpeg())."""


def bundled_ffmpeg_dir() -> Path:
    return app_dir() / "ffmpeg" / "bin"


def _registry_path_dirs() -> list[Path]:
    """PATH atual do registro: o PATH do processo fica desatualizado após um
    `winget install` até o próximo logon, então lemos direto do registro."""
    if sys.platform != "win32":
        return []
    import winreg  # noqa: PLC0415

    dirs: list[Path] = []
    for root, sub in (
        (winreg.HKEY_CURRENT_USER, r"Environment"),
        (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
    ):
        try:
            with winreg.OpenKey(root, sub) as k:
                value = str(winreg.QueryValueEx(k, "Path")[0])
        except OSError:
            continue
        dirs += [Path(os.path.expandvars(d)) for d in value.split(";") if d.strip()]
    return dirs


def _candidates(exe: str) -> list[Path]:
    name = exe + (".exe" if sys.platform == "win32" else "")
    roots = [Path(__file__).resolve().parent.parent / "ffmpeg" / "bin", bundled_ffmpeg_dir()]
    local = os.environ.get("LOCALAPPDATA")
    progfiles = os.environ.get("ProgramFiles", r"C:\Program Files")
    if local:
        roots.append(Path(local) / "Microsoft" / "WinGet" / "Links")
    roots.append(Path(progfiles) / "WinGet" / "Links")
    # Pacotes do winget (Gyan.FFmpeg / BtbN) mesmo sem os atalhos em Links
    for base in ([Path(local) / "Microsoft" / "WinGet" / "Packages"] if local else []) + [
        Path(progfiles) / "WinGet" / "Packages"
    ]:
        if base.is_dir():
            for pkg in sorted(base.glob("*FFmpeg*"), reverse=True):
                roots += sorted(pkg.glob("*/bin"), reverse=True)
                roots.append(pkg / "bin")
    home = Path.home()
    roots += [
        home / "scoop" / "shims",
        Path(os.environ.get("ProgramData", r"C:\ProgramData")) / "chocolatey" / "bin",
        Path(r"C:\ffmpeg\bin"),
        Path(progfiles) / "ffmpeg" / "bin",
    ]
    roots += _registry_path_dirs()
    return [r / name for r in roots]


@lru_cache(maxsize=None)
def find_tool(exe: str) -> str:
    env = os.environ.get(f"UU_{exe.upper()}")
    if env and Path(env).is_file():
        return env
    found = shutil.which(exe)
    if found:
        return found
    for c in _candidates(exe):
        try:
            if c.is_file():
                return str(c)
        except OSError:
            continue
    raise ToolNotFoundError(
        f"{exe} não encontrado. Clique em 'Baixar FFmpeg' na janela do programa, ou rode "
        "uupscale.bat --install-ffmpeg"
    )


def reset_tool_cache() -> None:
    find_tool.cache_clear()
    available_encoders.cache_clear()


# Builds para Windows com NVENC/NVDEC (CUDA), com hash SHA-256 publicado pelos autores.
FFMPEG_SOURCES = [
    (
        "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip",
        "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip.sha256",
    ),
    (
        "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
        "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/checksums.sha256",
    ),
]


def _fetch(url: str, timeout: int = 60):
    import urllib.request  # noqa: PLC0415

    req = urllib.request.Request(url, headers={"User-Agent": "UniversalUpscaler"})
    return urllib.request.urlopen(req, timeout=timeout)


def _expected_sha256(checksum_url: str, zip_name: str) -> str:
    text = _fetch(checksum_url).read().decode("utf-8", "replace")
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 1 and len(parts[0]) == 64:
            return parts[0].lower()
        if len(parts) >= 2 and parts[-1].lstrip("*") == zip_name and len(parts[0]) == 64:
            return parts[0].lower()
    raise RuntimeError(f"hash de {zip_name} não encontrado em {checksum_url}")


def download_ffmpeg(progress=None, log_fn=None) -> Path:
    """Baixa um FFmpeg portátil (com NVENC) para %LOCALAPPDATA%\\UniversalUpscaler\\ffmpeg\\bin.

    Só ffmpeg.exe e ffprobe.exe são extraídos, com nomes fixos (sem risco de "zip slip").
    """
    import hashlib  # noqa: PLC0415
    import tempfile  # noqa: PLC0415
    import zipfile  # noqa: PLC0415

    say = log_fn or (lambda m: None)
    dest = bundled_ffmpeg_dir()
    dest.mkdir(parents=True, exist_ok=True)
    errors = []
    for url, sums in FFMPEG_SOURCES:
        zip_name = url.rsplit("/", 1)[-1]
        try:
            say(f"Baixando FFmpeg de {url.split('/')[2]} ...")
            expected = _expected_sha256(sums, zip_name)
            with tempfile.TemporaryDirectory(prefix="uu_ffmpeg_") as tmp:
                zpath = Path(tmp) / zip_name
                h = hashlib.sha256()
                with _fetch(url, 120) as resp, open(zpath, "wb") as out:
                    total = int(resp.headers.get("Content-Length") or 0)
                    done = 0
                    while chunk := resp.read(1 << 20):
                        out.write(chunk)
                        h.update(chunk)
                        done += len(chunk)
                        if progress:
                            progress(done, total)
                if h.hexdigest() != expected:
                    raise RuntimeError("SHA-256 não confere (download corrompido)")
                with zipfile.ZipFile(zpath) as zf:
                    for exe in ("ffmpeg.exe", "ffprobe.exe"):
                        member = next(n for n in zf.namelist() if n.lower().endswith("/bin/" + exe))
                        tmp_exe = dest / (exe + ".part")
                        with zf.open(member) as src, open(tmp_exe, "wb") as out:
                            shutil.copyfileobj(src, out)
                        os.replace(tmp_exe, dest / exe)
            reset_tool_cache()
            say(f"FFmpeg instalado em {dest}")
            return dest
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{zip_name}: {exc}")
            say(f"Falhou ({exc}); tentando outra fonte...")
    raise RuntimeError("Não foi possível baixar o FFmpeg: " + " | ".join(errors))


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

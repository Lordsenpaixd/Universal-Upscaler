"""Verificação rígida de plataforma: Windows 11 26H2 (ou mais novo) + NVIDIA RTX 4060.

O programa é otimizado exclusivamente para essa combinação. Para desenvolvimento
(testes automatizados em outras máquinas) existe a variável de ambiente
``UU_ALLOW_UNSUPPORTED=1``, que transforma os erros em avisos. Esse modo NÃO é
suportado.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from dataclasses import dataclass

log = logging.getLogger(__name__)

#: Versão mínima do Windows exigida (ano, semestre) -> 26H2
MIN_DISPLAY_VERSION = (26, 2)
#: Windows 11 começa no build 22000; 24H2/25H2 usam a base 26100/26200.
MIN_WIN11_BUILD = 22000
MIN_26H2_BASE_BUILD = 26100

#: RTX 4060 / 4060 Ti / 4060 Laptop são todas Ada Lovelace (AD106/AD107), sm_89.
REQUIRED_COMPUTE_CAPABILITY = (8, 9)
REQUIRED_GPU_PATTERN = re.compile(r"RTX\s*4060", re.IGNORECASE)


class PlatformError(RuntimeError):
    """A máquina não atende aos requisitos (Windows 11 26H2 + RTX 4060)."""


def unsupported_allowed() -> bool:
    return os.environ.get("UU_ALLOW_UNSUPPORTED", "").strip() in {"1", "true", "yes"}


def parse_display_version(text: str) -> tuple[int, int] | None:
    """Converte "26H2" -> (26, 2). Retorna None se o formato for desconhecido."""
    m = re.fullmatch(r"\s*(\d{2})H([12])\s*", text or "", re.IGNORECASE)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


@dataclass(frozen=True)
class WindowsInfo:
    display_version: str
    build: int
    ubr: int

    @property
    def pretty(self) -> str:
        return f"Windows 11 {self.display_version} (build {self.build}.{self.ubr})"


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    total_vram_gb: float
    compute_capability: tuple[int, int]

    @property
    def pretty(self) -> str:
        cc = ".".join(map(str, self.compute_capability))
        return f"{self.name} ({self.total_vram_gb:.1f} GB, sm_{cc.replace('.', '')})"


def read_windows_info() -> WindowsInfo:
    if sys.platform != "win32":
        raise PlatformError(
            "Este programa é compatível apenas com Windows 11 26H2 "
            f"(sistema detectado: {sys.platform})."
        )
    import winreg  # noqa: PLC0415 - só existe no Windows

    key_path = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion"
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:

        def q(name: str, default=None):
            try:
                return winreg.QueryValueEx(key, name)[0]
            except OSError:
                return default

        display = str(q("DisplayVersion", "") or "")
        build = int(q("CurrentBuildNumber", "0") or 0)
        ubr = int(q("UBR", 0) or 0)
    return WindowsInfo(display, build, ubr)


def check_windows() -> WindowsInfo | None:
    try:
        info = read_windows_info()
        problems = []
        real_build = sys.getwindowsversion().build  # type: ignore[attr-defined]
        if max(info.build, real_build) < MIN_WIN11_BUILD:
            problems.append(f"build {info.build} não é Windows 11")
        ver = parse_display_version(info.display_version)
        if ver is None or ver < MIN_DISPLAY_VERSION or info.build < MIN_26H2_BASE_BUILD:
            problems.append(
                f"versão {info.display_version or 'desconhecida'} (build {info.build}); "
                "é necessário Windows 11 26H2 ou superior"
            )
        if problems:
            raise PlatformError("Sistema operacional não suportado: " + "; ".join(problems))
        return info
    except PlatformError as exc:
        if unsupported_allowed():
            log.warning("[MODO NÃO SUPORTADO] %s", exc)
            return None
        raise


def select_gpu() -> GpuInfo:
    """Seleciona a RTX 4060 entre as GPUs CUDA e a torna o dispositivo atual."""
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise PlatformError(
            "CUDA não está disponível. Instale o driver NVIDIA mais recente (Game Ready ou "
            "Studio, versão 570+) e o PyTorch com CUDA 12.8 (execute install.bat)."
        )
    found: list[str] = []
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        cc = (props.major, props.minor)
        found.append(f"{props.name} (sm_{props.major}{props.minor})")
        if REQUIRED_GPU_PATTERN.search(props.name) and cc == REQUIRED_COMPUTE_CAPABILITY:
            torch.cuda.set_device(idx)
            return GpuInfo(idx, props.name, props.total_memory / 1024**3, cc)

    msg = "Nenhuma NVIDIA GeForce RTX 4060 encontrada. GPUs detectadas: " + (
        ", ".join(found) or "nenhuma"
    )
    if unsupported_allowed() and torch.cuda.device_count() > 0:
        log.warning("[MODO NÃO SUPORTADO] %s", msg)
        props = torch.cuda.get_device_properties(0)
        return GpuInfo(0, props.name, props.total_memory / 1024**3, (props.major, props.minor))
    raise PlatformError(msg)


def verify_platform() -> tuple[WindowsInfo | None, GpuInfo]:
    """Executa todas as verificações. Lança PlatformError se algo não for compatível."""
    win = check_windows()
    gpu = select_gpu()
    return win, gpu

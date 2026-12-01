"""Ajustes de CPU, RAM e processo — calibrados para Ryzen 5 5500 + RTX 4060.

Divisão de trabalho (cada componente faz o que faz melhor):
  GPU  (RTX 4060): decodificação NVDEC, inferência FP16/TensorRT, conversão de cor,
                   redimensionamento e codificação NVENC.
  CPU  (5500, 6C/12T): demux/mux, E/S de pipes, decodificação/compressão de imagens
                   em paralelo e decodificação por software quando o NVDEC não suporta
                   o codec. Rodar a rede neural na CPU deixaria tudo ~100x mais lento,
                   por isso ela não divide a inferência com a GPU.
  RAM: fila de quadros pré-carregados em memória "pinned" (DMA direto), absorvendo
       variações do decodificador/encoder sem deixar a GPU ociosa.
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache

log = logging.getLogger(__name__)

# Flags de CreateProcess (Windows)
CREATE_NO_WINDOW = 0x08000000
PRIORITY_FLAGS = {
    "normal": 0x00000020,  # NORMAL_PRIORITY_CLASS
    "above": 0x00008000,  # ABOVE_NORMAL_PRIORITY_CLASS
    "high": 0x00000080,  # HIGH_PRIORITY_CLASS
}

#: Orçamento de RAM pinned para a fila de quadros (limite superior).
MAX_QUEUE_RAM = 3 * 1024**3
MIN_QUEUE, MAX_QUEUE = 4, 48


@dataclass(frozen=True)
class HostInfo:
    cpu_name: str
    logical_cpus: int
    total_ram: int
    available_ram: int

    @property
    def is_ryzen_5500(self) -> bool:
        return "ryzen 5 5500" in self.cpu_name.lower() and "5500u" not in self.cpu_name.lower()

    @property
    def pretty(self) -> str:
        return (
            f"{self.cpu_name.strip()} ({self.logical_cpus} threads) | "
            f"RAM {self.available_ram / 1024**3:.1f}/{self.total_ram / 1024**3:.1f} GB livre"
        )


def _cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg  # noqa: PLC0415

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0])
        except OSError:
            pass
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform  # noqa: PLC0415

    return platform.processor() or "CPU desconhecida"


def _memory() -> tuple[int, int]:
    if sys.platform == "win32":

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(st)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
            return int(st.ullTotalPhys), int(st.ullAvailPhys)
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        return page * os.sysconf("SC_PHYS_PAGES"), page * os.sysconf("SC_AVPHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 16 * 1024**3, 8 * 1024**3


@lru_cache(maxsize=1)
def _static_info() -> tuple[str, int]:
    return _cpu_name(), os.cpu_count() or 4


def host_info() -> HostInfo:
    name, cpus = _static_info()
    total, avail = _memory()
    return HostInfo(name, cpus, total, avail)


# ---------------------------------------------------------------------- tuning
def torch_threads(logical: int) -> int:
    # A inferência é na GPU; poucos threads de CPU no PyTorch evitam disputar
    # núcleos com o FFmpeg e com a compressão de imagens. 5500 (12T) -> 4.
    return max(2, min(4, logical // 3))


def decoder_threads(logical: int) -> int:
    # Decodificação por software (codecs sem NVDEC): metade dos threads.
    # 5500 (12T) -> 6, deixando o resto para pipes, NVENC e Python.
    return max(2, logical // 2)


def image_workers(logical: int) -> int:
    # Compressão PNG/WebP é o gargalo em pastas de imagens: 5500 -> 5 workers.
    return max(2, logical // 2 - 1)


def queue_depth(frame_bytes: int, available_ram: int | None = None) -> int:
    """Quantos quadros (entrada+saída) manter em RAM pinned: até 12% da RAM livre."""
    avail = available_ram if available_ram is not None else host_info().available_ram
    budget = min(MAX_QUEUE_RAM, int(avail * 0.12))
    return max(MIN_QUEUE, min(MAX_QUEUE, budget // max(1, frame_bytes)))


def child_creationflags(priority: str = "above") -> int:
    if sys.platform != "win32":
        return 0
    return CREATE_NO_WINDOW | PRIORITY_FLAGS.get(priority, PRIORITY_FLAGS["above"])


def disable_power_throttling(handle: int | None = None) -> bool:
    """Desliga o EcoQoS / Power Throttling do Windows 11 para o processo.

    Sem isso, quando a janela é minimizada o Windows pode jogar o processo para os
    núcleos/frequências de economia, derrubando o fps do upscale.
    """
    if sys.platform != "win32":
        return False
    try:

        class PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):  # noqa: N801
            _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]

        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        h = handle if handle is not None else k32.GetCurrentProcess()
        state = PROCESS_POWER_THROTTLING_STATE(1, 0x1 | 0x4, 0)  # EXECUTION_SPEED | IGNORE_TIMER_RESOLUTION
        ok = k32.SetProcessInformation(ctypes.c_void_p(h), 4, ctypes.byref(state), ctypes.sizeof(state))
        return bool(ok)
    except Exception:  # noqa: BLE001
        return False


def tune_child(proc: subprocess.Popen) -> None:
    handle = getattr(proc, "_handle", None)
    if handle is not None:
        disable_power_throttling(int(handle))


_tuned = False


def tune_process(priority: str = "above") -> HostInfo:
    """Aplica os ajustes ao processo atual (uma vez). Retorna as informações do host."""
    global _tuned
    info = host_info()
    if _tuned:
        return info
    _tuned = True
    import torch  # noqa: PLC0415

    torch.set_num_threads(torch_threads(info.logical_cpus))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # já inicializado
    if sys.platform == "win32":
        try:
            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            k32.SetPriorityClass(k32.GetCurrentProcess(), PRIORITY_FLAGS.get(priority, PRIORITY_FLAGS["above"]))
        except Exception:  # noqa: BLE001
            pass
        disable_power_throttling()
    return info


def pcie_link() -> str | None:
    """Geração/largura PCIe atual da GPU (informativo)."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        parts = [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]
        return f"PCIe Gen{parts[0]} x{parts[1]} (máx. Gen{parts[2]} x{parts[3]})"
    except Exception:  # noqa: BLE001
        return None

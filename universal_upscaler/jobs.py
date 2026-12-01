"""Orquestração comum à CLI e à GUI."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from . import hardware, models, platform_check
from .engine import EngineOptions, Upscaler, configure_torch
from .image import IMAGE_EXTS, upscale_images
from .video import DEFAULT_ENCODER, VIDEO_EXTS, Cancelled, ProgressFn, VideoJob, upscale_video

log = logging.getLogger(__name__)

LogFn = Callable[[str], None]


@dataclass
class Settings:
    model: str = models.DEFAULT_MODEL
    denoise: float = 0.5
    engine: EngineOptions = field(default_factory=EngineOptions)
    encoder: str = DEFAULT_ENCODER
    cq: int = 19
    preset: str = "p5"
    target_height: int | None = None
    target_scale: float | None = None
    video_container: str = ".mkv"
    image_format: str = ".png"
    start: float | None = None
    duration: float | None = None
    hw_decode: bool = True
    deinterlace: bool = False
    overwrite: bool = False
    suffix: str = "_upscaled"
    #: Prioridade do processo e do FFmpeg: "normal" | "above" | "high"
    priority: str = "above"
    #: Quadros de vídeo em RAM (None = automático pela RAM livre)
    queue_frames: int | None = None
    #: Threads de CPU para imagens (None = automático: 5 no Ryzen 5 5500)
    image_workers: int | None = None


def collect_inputs(items: Iterable[str | Path]) -> list[Path]:
    exts = VIDEO_EXTS | IMAGE_EXTS
    out: list[Path] = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            out += sorted(
                f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in exts and ".partial." not in f.name
            )
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(f"Entrada não encontrada: {p}")
    return out


def is_video(p: Path) -> bool:
    return p.suffix.lower() in VIDEO_EXTS


def output_for(src: Path, out_dir: Path | None, s: Settings) -> Path:
    ext = s.video_container if is_video(src) else s.image_format
    return (out_dir or src.parent) / f"{src.stem}{s.suffix}{ext}"


@dataclass
class Callbacks:
    progress: ProgressFn | None = None
    file_started: Callable[[int, int, Path], None] | None = None
    file_done: Callable[[Path, Path], None] | None = None
    file_failed: Callable[[Path, BaseException], None] | None = None


class Session:
    """Verifica a plataforma, ajusta o hardware, carrega o modelo e processa arquivos."""

    def __init__(self, settings: Settings, log_fn: LogFn | None = None, verify: bool = True):
        self.s = settings
        self.say = log_fn or log.info
        if verify:
            win, gpu = platform_check.verify_platform()
            self.say(f"Sistema: {win.pretty if win else 'não verificado'} | GPU: {gpu.pretty}")
        host = hardware.tune_process(settings.priority)
        tuned = " (perfil Ryzen 5 5500)" if host.is_ryzen_5500 else ""
        self.say(f"CPU: {host.pretty}{tuned}")
        configure_torch()
        spec = models.MODELS.get(settings.model)
        denoise = settings.denoise if spec and spec.denoise_partner else None
        last = [-1]

        def dl_progress(done: int, total: int) -> None:
            pct = int(done * 100 / total) if total else 0
            if pct // 10 != last[0]:
                last[0] = pct // 10
                self.say(f"Baixando modelo... {pct}%")

        loaded = models.load(settings.model, denoise=denoise, progress=dl_progress)
        self.say(f"Modelo: {loaded.label} ({loaded.arch}, {loaded.scale}x)")
        self.upscaler = Upscaler(loaded, settings.engine, self.say)
        self.say(f"Backend: {self.upscaler.backend} | precisão: {str(self.upscaler.dtype).replace('torch.', '')}")

    def _video_job(self, src: Path, dst: Path) -> VideoJob:
        s = self.s
        return VideoJob(
            input=src,
            output=dst,
            encoder=s.encoder,
            cq=s.cq,
            preset=s.preset,
            target_height=s.target_height,
            target_scale=s.target_scale,
            start=s.start,
            duration=s.duration,
            hw_decode=s.hw_decode,
            deinterlace=s.deinterlace,
            priority=s.priority,
            queue_frames=s.queue_frames,
        )

    def process_all(
        self,
        files: list[Path],
        out_dir: Path | None = None,
        cb: Callbacks | None = None,
        cancel: threading.Event | None = None,
    ) -> int:
        """Processa a fila. Vídeos um a um; imagens em lote paralelo. Retorna nº de falhas."""
        cb = cb or Callbacks()
        cancel = cancel or threading.Event()
        self.upscaler.cancel = cancel
        failures = 0
        pending: list[tuple[Path, Path]] = []
        for src in files:
            dst = output_for(src, out_dir, self.s)
            if dst.exists() and not self.s.overwrite:
                self.say(f"Pulando {src.name}: {dst.name} já existe (ative sobrescrever).")
                continue
            if dst.resolve() == src.resolve():
                self.say(f"Pulando {src.name}: a saída sobrescreveria a entrada.")
                continue
            pending.append((src, dst))

        videos = [(s, d) for s, d in pending if is_video(s)]
        images = [(s, d) for s, d in pending if not is_video(s)]
        total = len(pending)
        index = 0
        for src, dst in videos:
            if cancel.is_set():
                raise Cancelled()
            if cb.file_started:
                cb.file_started(index, total, src)
            index += 1
            try:
                upscale_video(self.upscaler, self._video_job(src, dst), cb.progress, cancel, self.say)
                if cb.file_done:
                    cb.file_done(src, dst)
            except Cancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                failures += 1
                log.debug("falha em %s", src, exc_info=True)
                if cb.file_failed:
                    cb.file_failed(src, exc)

        if images:
            if cb.file_started:
                cb.file_started(index, total, images[0][0])
            done = [index]

            def on_done(src: Path, dst: Path) -> None:
                done[0] += 1
                self.say(f"Imagem salva: {dst}")
                if cb.file_done:
                    cb.file_done(src, dst)
                if cb.file_started and done[0] < total:
                    cb.file_started(done[0], total, src)

            failures += upscale_images(
                self.upscaler,
                images,
                self.s.target_height,
                self.s.target_scale,
                cancel=cancel,
                on_done=on_done,
                on_error=cb.file_failed,
                workers=self.s.image_workers,
            )
            if cancel.is_set():
                raise Cancelled()
        return failures

"""Protocolo JSON-lines usado pela interface WinUI 3 (ou qualquer outro front-end).

Cada linha do stdout é um objeto JSON com o campo "type":
  check        {ok, windows, gpu, cpu, ryzen_5500, pcie, tensorrt, ffmpeg, ffmpeg_missing, encoders, message}
  models       {models: [{id, name, description, scale, category, denoise}]}
  log          {msg}
  download     {what, done, total}
  file_started {index, total, name, path}
  progress     {done, total, fps, eta}
  file_done    {src, dst}
  file_failed  {src, error}
  finished     {ok, cancelled, failures, message, seconds}
Logs técnicos vão para o stderr. Para cancelar, escreva a linha "cancel" no stdin.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any

from . import hardware, models, paths, platform_check
from .errors import Cancelled
from .video import ENCODERS

log = logging.getLogger(__name__)
_lock = threading.Lock()


def emit(kind: str, **data: Any) -> None:
    line = json.dumps({"type": kind, **data}, ensure_ascii=False, default=str)
    with _lock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def _setup_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass


def check() -> int:
    info: dict[str, Any] = {"windows": None, "gpu": None, "ffmpeg": None, "encoders": [], "ffmpeg_missing": False}
    problems: list[str] = []
    try:
        win = platform_check.check_windows()
        info["windows"] = win.pretty if win else "não verificado"
    except platform_check.PlatformError as e:
        problems.append(str(e))
    try:
        info["gpu"] = platform_check.select_gpu().pretty
    except Exception as e:  # noqa: BLE001
        problems.append(str(e))
    host = hardware.host_info()
    info["cpu"] = host.pretty
    info["ryzen_5500"] = host.is_ryzen_5500
    info["pcie"] = hardware.pcie_link()
    try:
        paths.reset_tool_cache()
        info["ffmpeg"] = paths.ffmpeg()
        paths.ffprobe()
        encs = paths.available_encoders()
        info["encoders"] = [k for k, e in ENCODERS.items() if e.ffmpeg_name in encs]
    except paths.ToolNotFoundError:
        info["ffmpeg_missing"] = True
        problems.append("FFmpeg não encontrado")
    from . import trt_backend

    info["tensorrt"] = trt_backend.is_available()
    ok = not problems
    emit("check", ok=ok, message="; ".join(problems) if problems else "Tudo pronto", **info)
    return 0 if ok else 1


def list_models() -> int:
    emit(
        "models",
        models=[
            {
                "id": m.id,
                "name": m.name,
                "description": m.description,
                "scale": m.scale,
                "category": m.category,
                "denoise": m.denoise_partner is not None,
            }
            for m in models.MODELS.values()
        ],
    )
    return 0


def install_ffmpeg() -> int:
    try:
        emit("log", msg=f"FFmpeg já disponível: {paths.ffmpeg()}")
        emit("finished", ok=True, cancelled=False, failures=0, message="FFmpeg disponível", seconds=0)
        return 0
    except paths.ToolNotFoundError:
        pass
    last = [0.0]

    def prog(done: int, total: int) -> None:
        now = time.perf_counter()
        if now - last[0] > 0.2 or done == total:
            last[0] = now
            emit("download", what="ffmpeg", done=done, total=total)

    try:
        dest = paths.download_ffmpeg(prog, lambda m: emit("log", msg=m))
    except RuntimeError as e:
        emit("finished", ok=False, cancelled=False, failures=1, message=str(e), seconds=0)
        return 1
    emit("finished", ok=True, cancelled=False, failures=0, message=f"FFmpeg instalado em {dest}", seconds=0)
    return 0


def _watch_stdin(cancel: threading.Event) -> None:
    try:
        for line in sys.stdin:
            if line.strip().lower() == "cancel":
                cancel.set()
                emit("log", msg="Cancelando...")
                return
    except (OSError, ValueError):
        pass


def run(inputs: list[str], out_dir: Path | None, settings) -> int:
    from .jobs import Callbacks, Session, collect_inputs  # noqa: PLC0415

    cancel = threading.Event()
    threading.Thread(target=_watch_stdin, args=(cancel,), name="uu-stdin", daemon=True).start()
    t0 = time.perf_counter()
    say = lambda m: emit("log", msg=str(m))  # noqa: E731

    def finish(ok: bool, failures: int, message: str, cancelled: bool = False) -> int:
        emit(
            "finished", ok=ok, cancelled=cancelled, failures=failures, message=message,
            seconds=round(time.perf_counter() - t0, 1),
        )  # fmt: skip
        return 0 if ok else (130 if cancelled else 1)

    try:
        files = collect_inputs(inputs)
        if not files:
            return finish(False, 0, "Nenhum arquivo de vídeo/imagem encontrado.")
        session = Session(settings, say)
        session.upscaler.cancel = cancel
        last = [0.0]

        def progress(p) -> None:
            now = time.perf_counter()
            if now - last[0] > 0.2 or (p.total and p.done >= p.total):
                last[0] = now
                emit("progress", done=p.done, total=p.total, fps=round(p.fps, 3), eta=p.eta_s)

        cb = Callbacks(
            progress=progress,
            file_started=lambda i, n, f: emit("file_started", index=i, total=n, name=f.name, path=str(f)),
            file_done=lambda s, d: emit("file_done", src=str(s), dst=str(d)),
            file_failed=lambda s, e: emit("file_failed", src=str(s), error=str(e)),
        )
        failures = session.process_all(files, out_dir, cb, cancel)
    except Cancelled:
        return finish(False, 0, "Cancelado.", cancelled=True)
    except Exception as e:  # noqa: BLE001
        log.debug("falha", exc_info=True)
        return finish(False, 1, f"Erro: {e}")
    return finish(failures == 0, failures, f"Concluído. Falhas: {failures}")


def main_json(args, settings_factory) -> int:
    _setup_stdout()
    # logs técnicos no stderr; o stdout é exclusivo do protocolo
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING, stream=sys.stderr, force=True)
    if args.check:
        return check()
    if args.list_models:
        return list_models()
    if args.install_ffmpeg:
        return install_ffmpeg()
    if args.download_models:
        def prog(name: str, done: int, total: int) -> None:
            emit("download", what=name, done=done, total=total)

        try:
            models.download_all(prog)
        except Exception as e:  # noqa: BLE001
            emit("finished", ok=False, cancelled=False, failures=1, message=str(e), seconds=0)
            return 1
        emit("finished", ok=True, cancelled=False, failures=0, message="Modelos prontos", seconds=0)
        return 0
    return run(args.inputs, args.output, settings_factory(args))

"""Interface de linha de comando:  uupscale  (ou  python -m universal_upscaler)."""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from pathlib import Path

from . import __version__, hardware, models, paths, platform_check
from .engine import EngineOptions
from .video import ENCODERS, Cancelled, Progress

RESOLUTIONS = {"720p": 720, "1080p": 1080, "1440p": 1440, "2160p": 2160, "4k": 2160}


def _tile(v: str) -> int | None:
    if v == "auto":
        return None
    n = int(v)
    if n < 0:
        raise argparse.ArgumentTypeError("tile deve ser auto, 0 ou positivo")
    return n


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="uupscale",
        description="Upscaler de anime e filmes para NVIDIA RTX 4060 (Windows 11 26H2).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Exemplos:\n"
            "  uupscale episodio.mkv --model anime-video --res 2160p\n"
            "  uupscale filme.mp4 --model film-fast --denoise 0.3 --res 1080p --encoder av1\n"
            "  uupscale pasta_de_imagens -o saida --model anime-hq\n"
            "  uupscale episodio.mkv --start 120 --duration 10   (prévia de 10 s)\n"
        ),
    )
    p.add_argument("inputs", nargs="*", help="arquivos de vídeo/imagem ou pastas")
    p.add_argument("-o", "--output", type=Path, help="pasta de saída (padrão: ao lado do original)")
    p.add_argument("-m", "--model", default=models.DEFAULT_MODEL, help="id do catálogo ou caminho .pth/.safetensors")
    p.add_argument("--denoise", type=float, default=0.5, help="força do denoise 0..1 (modelo film-fast)")

    g = p.add_argument_group("resolução de saída")
    x = g.add_mutually_exclusive_group()
    x.add_argument("--res", choices=sorted(RESOLUTIONS), help="altura final (mantém o aspecto)")
    x.add_argument("--height", type=int, help="altura final em pixels")
    x.add_argument("--scale", type=float, help="fator final, ex.: 2 com modelo 4x")

    g = p.add_argument_group("vídeo")
    g.add_argument("--encoder", choices=sorted(ENCODERS), default="hevc")
    g.add_argument("--cq", type=int, default=19, help="qualidade constante NVENC (menor = melhor; 16-24)")
    g.add_argument("--preset", default="p5", choices=[f"p{i}" for i in range(1, 8)], help="p1 rápido ... p7 qualidade")
    g.add_argument("--container", choices=["mkv", "mp4"], default="mkv")
    g.add_argument("--start", type=float, help="início em segundos")
    g.add_argument("--duration", type=float, help="duração em segundos (útil para prévias)")
    g.add_argument("--no-hwdecode", action="store_true", help="desativa decodificação NVDEC")
    g.add_argument("--deinterlace", action="store_true", help="desentrelaça (bwdif) antes do upscale")

    g = p.add_argument_group("imagem")
    g.add_argument("--image-format", choices=["png", "webp", "jpg"], default="png")

    g = p.add_argument_group("desempenho (RTX 4060)")
    g.add_argument("--backend", choices=["auto", "tensorrt", "pytorch"], default="auto")
    g.add_argument("--tile", type=_tile, default=None, help="auto | 0 (quadro inteiro) | tamanho do bloco")
    g.add_argument("--tile-pad", type=int, default=16)
    g.add_argument("--tile-batch", type=int, default=None)
    g.add_argument("--compile", action="store_true", help="torch.compile (requer triton-windows)")
    g.add_argument("--fp32", action="store_true", help="desativa FP16 (mais lento)")
    g.add_argument(
        "--trt-static", action="store_true",
        help="engine TensorRT por resolução (um pouco mais rápida; reconstrói a cada tamanho novo)",
    )

    g = p.add_argument_group("CPU e RAM (padrões calibrados p/ Ryzen 5 5500)")
    g.add_argument("--priority", choices=["normal", "above", "high"], default="above", help="prioridade do processo")
    g.add_argument("--queue-frames", type=int, default=None, help="quadros pré-carregados em RAM (padrão: auto)")
    g.add_argument("--image-workers", type=int, default=None, help="threads de CPU p/ imagens (padrão: auto)")

    p.add_argument("-y", "--overwrite", action="store_true")
    p.add_argument("--suffix", default="_upscaled", help="sufixo do arquivo de saída")
    p.add_argument("--list-models", action="store_true", help="lista os modelos gratuitos")
    p.add_argument("--download-models", action="store_true", help="baixa todos os modelos do catálogo")
    p.add_argument("--check", action="store_true", help="verifica sistema, GPU, FFmpeg e TensorRT")
    p.add_argument("--install-ffmpeg", action="store_true", help="baixa um FFmpeg portátil com NVENC, se faltar")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--json", action="store_true", help="eventos JSON por linha no stdout (usado pela interface WinUI 3)")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def _fmt_time(sec: float | None) -> str:
    if sec is None:
        return "--:--"
    sec = int(sec)
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def _progress_printer():
    def show(p: Progress) -> None:
        bar_w = 30
        filled = int(bar_w * p.fraction)
        total = p.total or "?"
        sys.stdout.write(
            f"\r[{'#' * filled}{'.' * (bar_w - filled)}] {p.done}/{total} "
            f"{p.fps:6.2f} fps  ETA {_fmt_time(p.eta_s)}   "
        )
        sys.stdout.flush()
        if p.total and p.done >= p.total:
            sys.stdout.write("\n")

    return show


def cmd_check() -> int:
    ok = True
    try:
        win = platform_check.check_windows()
        print(f"[OK] {win.pretty if win else 'SO não verificado (modo não suportado)'}")
    except platform_check.PlatformError as e:
        print(f"[ERRO] {e}")
        ok = False
    try:
        import torch

        gpu = platform_check.select_gpu()
        print(f"[OK] GPU: {gpu.pretty} | PyTorch {torch.__version__} CUDA {torch.version.cuda}")
    except Exception as e:  # noqa: BLE001
        print(f"[ERRO] GPU: {e}")
        ok = False
    host = hardware.host_info()
    print(f"[OK] CPU: {host.pretty}" + ("  -> perfil Ryzen 5 5500 ativo" if host.is_ryzen_5500 else ""))
    w = host.logical_cpus
    print(
        f"     threads: PyTorch {hardware.torch_threads(w)} | decoder {hardware.decoder_threads(w)} | "
        f"imagens {hardware.image_workers(w)} | fila 1080p->4K: {hardware.queue_depth(28 * 1024**2, host.available_ram)} quadros"
    )
    link = hardware.pcie_link()
    if link:
        print(f"[OK] {link}  (em repouso a GPU pode reportar Gen1; Ryzen 5 5500 = Gen3)")
    try:
        encs = paths.available_encoders()
        print(f"[OK] FFmpeg: {paths.ffmpeg()}")
        for key, enc in ENCODERS.items():
            print(f"     {'[OK]' if enc.ffmpeg_name in encs else '[--]'} {enc.label} ({key})")
    except Exception as e:  # noqa: BLE001
        print(f"[ERRO] FFmpeg: {e}")
        ok = False
    from . import trt_backend

    if trt_backend.is_available():
        import tensorrt

        print(f"[OK] TensorRT {tensorrt.__version__} (backend mais rápido)")
    else:
        print("[--] TensorRT não instalado (opcional; usando PyTorch CUDA)")
    return 0 if ok else 1


def settings_from_args(args):
    from .jobs import Settings

    return Settings(
        model=args.model,
        denoise=args.denoise,
        engine=EngineOptions(
            backend=args.backend,
            tile=args.tile,
            tile_pad=args.tile_pad,
            tile_batch=args.tile_batch,
            compile=args.compile,
            trt_dynamic=False if args.trt_static else None,
            half=not args.fp32,
        ),
        encoder=args.encoder,
        cq=args.cq,
        preset=args.preset,
        target_height=RESOLUTIONS.get(args.res) if args.res else args.height,
        target_scale=args.scale,
        video_container="." + args.container,
        image_format="." + args.image_format,
        start=args.start,
        duration=args.duration,
        hw_decode=not args.no_hwdecode,
        deinterlace=args.deinterlace,
        overwrite=args.overwrite,
        suffix=args.suffix,
        priority=args.priority,
        queue_frames=args.queue_frames,
        image_workers=args.image_workers,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.json:
        from .protocol import main_json

        return main_json(args, settings_from_args)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.list_models:
        for m in models.MODELS.values():
            extra = "  (suporta --denoise)" if m.denoise_partner else ""
            print(f"{m.id:<13} {m.scale}x  {m.name}{extra}\n{'':<17}{m.description}")
        return 0
    if args.check:
        return cmd_check()
    if args.install_ffmpeg:
        try:
            print(f"FFmpeg já disponível: {paths.ffmpeg()}")
            return 0
        except paths.ToolNotFoundError:
            pass
        last = [-1]

        def show(d: int, t: int) -> None:
            pct = d * 100 // max(t, 1)
            if pct != last[0]:
                last[0] = pct
                print(f"\r  {pct}%", end="", flush=True)

        try:
            paths.download_ffmpeg(show, lambda m: print("\n" + m))
        except RuntimeError as e:
            print(f"\nERRO: {e}", file=sys.stderr)
            return 1
        return 0
    if args.download_models:
        models.download_all(lambda n, d, t: print(f"\r{n}: {d * 100 // max(t, 1)}%", end="", flush=True))
        print("\nModelos prontos em", paths.models_dir())
        return 0
    if not args.inputs:
        build_parser().print_help()
        return 2

    from .jobs import Callbacks, Session, collect_inputs

    s = settings_from_args(args)
    try:
        files = collect_inputs(args.inputs)
        if not files:
            print("Nenhum arquivo de vídeo/imagem encontrado.")
            return 2
        session = Session(s, print)
    except platform_check.PlatformError as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 3
    except Exception as e:  # noqa: BLE001
        print(f"ERRO: {e}", file=sys.stderr)
        return 1

    cancel = threading.Event()
    t0 = time.perf_counter()

    def started(i: int, n: int, f: Path) -> None:
        print(f"\n[{i + 1}/{n}] {f}")

    def failed(f: Path, e: BaseException) -> None:
        logging.getLogger(__name__).debug("falha", exc_info=e)
        print(f"\nERRO em {f.name}: {e}", file=sys.stderr)

    try:
        failures = session.process_all(
            files, args.output, Callbacks(_progress_printer(), started, None, failed), cancel
        )
    except (KeyboardInterrupt, Cancelled):
        cancel.set()
        print("\nCancelado.")
        return 130
    print(f"\nFinalizado em {_fmt_time(time.perf_counter() - t0)}. Falhas: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

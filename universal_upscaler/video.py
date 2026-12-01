"""Pipeline de vídeo: FFmpeg (NVDEC) -> GPU (cor + modelo + cor) -> FFmpeg (NVENC).

Estágios em paralelo:
  leitor (thread/CPU) : lê quadros NV12/P010 do FFmpeg direto em buffers RAM "pinned";
  GPU  (stream cópia) : host->device assíncrono;
  GPU  (stream cálculo): YUV->RGB, upscale, resize, RGB->YUV;
  GPU  (stream cópia) : device->host assíncrono, sobreposto ao próximo quadro;
  escritor (thread/CPU): espera o evento CUDA e envia os bytes ao NVENC.
Nenhuma conversão de cor roda na CPU (sem swscale), e o tráfego PCIe é metade do
RGB — essencial no Ryzen 5 5500, que só tem PCIe 3.0.
Áudio, legendas (incl. ASS) e anexos (fontes) são copiados sem reencode.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import queue
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable

import torch

from . import color, hardware, paths
from .color import NV12, P010, RGB24, RGB48, PipeFormat
from .engine import Upscaler, resize
from .errors import Cancelled  # noqa: F401  (reexportado como video.Cancelled)

log = logging.getLogger(__name__)

VIDEO_EXTS = {".mkv", ".mp4", ".m4v", ".mov", ".avi", ".webm", ".ts", ".m2ts", ".wmv", ".flv", ".mpg", ".mpeg", ".vob"}




# ---------------------------------------------------------------------- encoders
@dataclass(frozen=True)
class EncoderSpec:
    ffmpeg_name: str
    label: str
    ten_bit: bool
    max_dim: int
    extra: tuple[str, ...] = ()


#: Ada Lovelace (RTX 40) possui NVENC de 8ª geração: H.264, HEVC e AV1 10-bit.
ENCODERS: dict[str, EncoderSpec] = {
    "hevc": EncoderSpec("hevc_nvenc", "HEVC 10-bit (NVENC)", True, 8192, ("-profile:v", "main10", "-tier", "high")),
    "av1": EncoderSpec("av1_nvenc", "AV1 10-bit (NVENC)", True, 8192),
    "h264": EncoderSpec("h264_nvenc", "H.264 8-bit (NVENC)", False, 4096, ("-profile:v", "high")),
}
DEFAULT_ENCODER = "hevc"


def encoder_args(enc: EncoderSpec, cq: int, preset: str) -> list[str]:
    args = ["-c:v", enc.ffmpeg_name]
    if enc.ffmpeg_name.endswith("_nvenc"):
        args += [
            "-preset", preset, "-tune", "hq", "-rc", "vbr", "-cq", str(cq), "-b:v", "0",
            "-spatial-aq", "1", "-temporal-aq", "1", "-aq-strength", "8",
            "-rc-lookahead", "32", "-bf", "3", "-b_ref_mode", "middle",
        ]  # fmt: skip
    return args + list(enc.extra)


# ---------------------------------------------------------------------- probe
@dataclass
class VideoInfo:
    path: Path
    width: int
    height: int
    fps: Fraction
    frames: int
    duration: float
    pix_fmt: str
    color_space: str | None
    color_primaries: str | None
    color_transfer: str | None
    color_range: str | None
    field_order: str | None
    codec: str

    @property
    def high_bit_depth(self) -> bool:
        pf = self.pix_fmt or ""
        return any(t in pf for t in ("10", "12", "16"))

    @property
    def chroma_420(self) -> bool:
        pf = self.pix_fmt or ""
        return pf.startswith(("yuv420", "yuvj420", "nv12", "nv21", "p010", "p016"))

    @property
    def full_range(self) -> bool:
        return self.color_range == "pc" or (self.pix_fmt or "").startswith("yuvj")

    @property
    def is_hdr(self) -> bool:
        return self.color_transfer in {"smpte2084", "arib-std-b67"}

    @property
    def interlaced(self) -> bool:
        return self.field_order not in (None, "", "progressive", "unknown")


def _fraction(text: str | None) -> Fraction | None:
    try:
        f = Fraction(text) if text else None
    except (ValueError, ZeroDivisionError):
        return None
    return f if f and f > 0 else None


def probe(path: Path) -> VideoInfo:
    cmd = [
        paths.ffprobe(), "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,pix_fmt,codec_name,"
        "color_space,color_primaries,color_transfer,color_range,field_order:format=duration",
        "-of", "json", str(path),
    ]  # fmt: skip
    res = subprocess.run(cmd, capture_output=True, text=True, creationflags=hardware.child_creationflags())
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe falhou para {path.name}: {res.stderr.strip()}")
    data = json.loads(res.stdout)
    if not data.get("streams"):
        raise RuntimeError(f"{path.name} não contém faixa de vídeo.")
    st = data["streams"][0]
    fps = _fraction(st.get("avg_frame_rate")) or _fraction(st.get("r_frame_rate")) or Fraction(24000, 1001)
    duration = float(data.get("format", {}).get("duration") or 0.0)
    frames = int(st.get("nb_frames") or 0) or int(round(duration * fps))

    def tag(key: str) -> str | None:
        v = st.get(key)
        return None if v in (None, "", "unknown", "reserved") else v

    return VideoInfo(
        path=path,
        width=int(st["width"]),
        height=int(st["height"]),
        fps=fps,
        frames=frames,
        duration=duration,
        pix_fmt=st.get("pix_fmt", ""),
        color_space=tag("color_space"),
        color_primaries=tag("color_primaries"),
        color_transfer=tag("color_transfer"),
        color_range=tag("color_range"),
        field_order=tag("field_order"),
        codec=st.get("codec_name", ""),
    )


# ---------------------------------------------------------------------- opções
@dataclass
class VideoJob:
    input: Path
    output: Path
    encoder: str = DEFAULT_ENCODER
    cq: int = 19
    preset: str = "p5"
    #: Altura final desejada (None = escala nativa do modelo). A largura segue o aspecto.
    target_height: int | None = None
    #: Fator final (alternativa a target_height), ex.: 2.0 com modelo 4x.
    target_scale: float | None = None
    start: float | None = None
    duration: float | None = None
    hw_decode: bool = True
    deinterlace: bool = False
    copy_audio: bool = True
    copy_subtitles: bool = True
    priority: str = "above"
    #: Quadros na fila de RAM (None = automático pela RAM livre).
    queue_frames: int | None = None
    extra_encoder_args: list[str] = field(default_factory=list)


@dataclass
class Progress:
    done: int
    total: int
    fps: float
    eta_s: float | None

    @property
    def fraction(self) -> float:
        return min(1.0, self.done / self.total) if self.total else 0.0


ProgressFn = Callable[[Progress], None]


def _clock(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def fit_trim(job: "VideoJob", info: "VideoInfo", say: Callable[[str], None] = log.info) -> "VideoJob":
    """Garante que o trecho pedido (prévia) exista no vídeo.

    Se o início estiver depois do fim (ex.: prévia "a partir de 120 s" num clipe de 79 s),
    o trecho é centralizado no vídeo em vez de não produzir nenhum quadro.
    """
    if not job.start or info.duration <= 0 or job.start < info.duration - 0.5:
        return job
    dur = min(job.duration or info.duration, info.duration)
    start = max(0.0, (info.duration - dur) / 2)
    say(
        f"Aviso: o início da prévia ({_clock(job.start)}) passa do fim do vídeo ({_clock(info.duration)}); "
        f"usando o trecho {_clock(start)} a {_clock(start + dur)}."
    )
    return dataclasses.replace(job, start=start, duration=dur if job.duration else None)


def output_size(w: int, h: int, scale: int, job: VideoJob) -> tuple[int, int]:
    """Calcula a resolução final (sempre par, exigência do 4:2:0)."""
    if job.target_height:
        out_h = int(job.target_height)
        out_w = round(w * out_h / h)
    elif job.target_scale:
        out_w, out_h = round(w * job.target_scale), round(h * job.target_scale)
    else:
        out_w, out_h = w * scale, h * scale
    return max(2, out_w - out_w % 2), max(2, out_h - out_h % 2)


def color_matrix(info: VideoInfo) -> str:
    cs = info.color_space or ""
    if cs.startswith("bt2020"):
        return "bt2020"
    if cs in {"bt470bg", "smpte170m"}:
        return "bt601"
    if cs == "bt709":
        return "bt709"
    # Sem tag: HD/UHD é BT.709 na prática; SD é BT.601.
    return "bt709" if info.height >= 720 else "bt601"


def input_format(info: VideoInfo) -> PipeFormat:
    """YUV 4:2:0 (caminho rápido, conversão na GPU) sempre que possível."""
    if info.chroma_420 and not info.full_range:
        return P010 if info.high_bit_depth else NV12
    # 4:2:2 / 4:4:4 / RGB / faixa completa: conversão pelo FFmpeg (caminho compatível)
    return RGB48 if info.high_bit_depth else RGB24


def output_format(enc: EncoderSpec) -> PipeFormat:
    return P010 if enc.ten_bit else NV12


_SWS = "flags=spline+accurate_rnd+full_chroma_int+full_chroma_inp"


def reader_cmd(info: VideoInfo, job: VideoJob, fmt: PipeFormat, threads: int) -> list[str]:
    cmd = [paths.ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", str(threads)]
    if job.hw_decode:
        cmd += ["-hwaccel", "cuda"]
    if job.start:
        cmd += ["-ss", f"{job.start:.3f}"]
    if job.duration:
        cmd += ["-t", f"{job.duration:.3f}"]
    cmd += ["-i", str(info.path), "-map", "0:v:0", "-an", "-sn", "-dn"]
    filters = []
    if job.deinterlace:
        filters.append("bwdif=mode=send_frame:deint=interlaced")
    if not fmt.yuv:
        in_range = "pc" if info.full_range else "tv"
        filters.append(f"scale=in_color_matrix={color_matrix(info)}:in_range={in_range}:{_SWS}")
    if filters:
        cmd += ["-vf", ",".join(filters), "-filter_threads", str(max(1, threads // 2))]
    cmd += ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", fmt.name, "pipe:1"]
    return cmd


def output_colors(info: VideoInfo) -> tuple[str, str, str, str]:
    """(matriz para conversão, primaries, trc, colorspace) da saída."""
    if info.is_hdr:
        return "bt2020", info.color_primaries or "bt2020", info.color_transfer or "smpte2084", "bt2020nc"
    return "bt709", "bt709", "bt709", "bt709"


def writer_cmd(info: VideoInfo, job: VideoJob, out_w: int, out_h: int, fmt: PipeFormat) -> list[str]:
    enc = ENCODERS[job.encoder]
    container = job.output.suffix.lower()
    _, prim, trc, space = output_colors(info)
    cmd = [
        paths.ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", fmt.name, "-s", f"{out_w}x{out_h}",
        "-framerate", f"{info.fps.numerator}/{info.fps.denominator}",
        "-color_range", "tv", "-colorspace", space, "-color_primaries", prim, "-color_trc", trc,
        "-i", "pipe:0",
    ]  # fmt: skip
    want_audio = job.copy_audio
    want_subs = job.copy_subtitles and container == ".mkv"
    if want_audio or want_subs:
        if job.start:
            cmd += ["-ss", f"{job.start:.3f}"]
        if job.duration:
            cmd += ["-t", f"{job.duration:.3f}"]
        cmd += ["-i", str(info.path)]
    cmd += ["-map", "0:v:0"]
    if want_audio:
        cmd += ["-map", "1:a?"]
    if want_subs:
        cmd += ["-map", "1:s?", "-map", "1:t?"]
    if want_audio or want_subs:
        cmd += ["-map_metadata", "1", "-map_chapters", "1" if not job.start else "-1"]
    cmd += ["-c", "copy"]  # áudio/legendas/anexos sem reencode
    # O quadro já chega em NV12/P010 (formatos nativos do NVENC): nenhum filtro na CPU.
    cmd += encoder_args(enc, job.cq, job.preset) + list(job.extra_encoder_args)
    cmd += [
        "-pix_fmt", fmt.name, "-color_range", "tv", "-color_primaries", prim,
        "-color_trc", trc, "-colorspace", space,
    ]  # fmt: skip
    if container in {".mp4", ".m4v", ".mov"}:
        if enc.ffmpeg_name.startswith("hevc"):
            cmd += ["-tag:v", "hvc1"]
        cmd += ["-movflags", "+faststart"]
    cmd += ["-metadata:s:v:0", "encoder=UniversalUpscaler", str(job.output)]
    return cmd


class _StderrTail(threading.Thread):
    """Drena o stderr de um processo (evita deadlock) e guarda as últimas linhas."""

    def __init__(self, proc: subprocess.Popen):
        super().__init__(daemon=True)
        self.proc = proc
        self.lines: deque[str] = deque(maxlen=30)

    def run(self) -> None:
        assert self.proc.stderr is not None
        for raw in iter(self.proc.stderr.readline, b""):
            self.lines.append(raw.decode("utf-8", "replace").rstrip())

    def text(self) -> str:
        return "\n".join(self.lines)


def _popen(cmd: list[str], priority: str, **kw) -> subprocess.Popen:
    log.debug("exec: %s", subprocess.list2cmdline(cmd))
    proc = subprocess.Popen(cmd, stderr=subprocess.PIPE, creationflags=hardware.child_creationflags(priority), **kw)
    hardware.tune_child(proc)
    return proc


@dataclass
class _StageStats:
    """Tempo acumulado por estágio, para apontar o gargalo do pipeline."""

    gpu: float = 0.0  # cálculo na GPU (cor + modelo + cor), medido por eventos CUDA
    decode_wait: float = 0.0  # GPU esperando o decodificador
    out_wait: float = 0.0  # GPU esperando buffer livre (encoder atrasado)
    encode_wait: float = 0.0  # tempo escrevendo no pipe do encoder

    def report(self, frames: int) -> str:
        n = max(1, frames - 1)
        ms = lambda v: v * 1000 / n  # noqa: E731
        parts = {
            "GPU (modelo)": ms(self.gpu),
            "espera do decoder": ms(self.decode_wait),
            "espera do encoder": ms(self.out_wait),
        }
        gargalo = max(parts, key=parts.get)
        detail = " | ".join(f"{k} {v:.1f} ms" for k, v in parts.items())
        return f"Por quadro: {detail} | escrita no NVENC {ms(self.encode_wait):.1f} ms -> gargalo: {gargalo}"


class FrameConverter:
    """Conversões de entrada/saída executadas na GPU."""

    def __init__(self, info: VideoInfo, in_fmt: PipeFormat, out_fmt: PipeFormat):
        self.w, self.h = info.width, info.height
        self.in_fmt, self.out_fmt = in_fmt, out_fmt
        self.in_matrix = color_matrix(info)
        self.out_matrix = output_colors(info)[0]

    def to_rgb(self, raw: torch.Tensor) -> torch.Tensor:
        if self.in_fmt.yuv:
            return color.yuv_to_rgb(raw, self.w, self.h, self.in_fmt, self.in_matrix)
        return color.rgb_packed_to_tensor(raw, self.w, self.h, self.in_fmt)

    def from_rgb(self, rgb: torch.Tensor) -> torch.Tensor:
        return color.rgb_to_yuv(rgb, self.out_fmt, self.out_matrix)


def upscale_video(
    up: Upscaler,
    job: VideoJob,
    progress: ProgressFn | None = None,
    cancel: threading.Event | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> Path:
    say = log_fn or log.info
    cancel = cancel or threading.Event()
    if job.encoder not in ENCODERS:
        raise ValueError(f"Encoder desconhecido: {job.encoder}")
    enc = ENCODERS[job.encoder]
    if enc.ffmpeg_name not in paths.available_encoders():
        raise RuntimeError(f"Seu FFmpeg não possui {enc.ffmpeg_name}. Instale uma versão completa (Gyan.FFmpeg).")

    info = probe(job.input)
    job = fit_trim(job, info, say)
    w, h = info.width, info.height
    out_w, out_h = output_size(w, h, up.scale, job)
    if max(out_w, out_h) > enc.max_dim:
        raise ValueError(f"{enc.label} suporta no máximo {enc.max_dim}px; saída seria {out_w}x{out_h}.")

    in_fmt, out_fmt = input_format(info), output_format(enc)
    conv = FrameConverter(info, in_fmt, out_fmt)
    in_bytes, out_bytes = in_fmt.frame_bytes(w, h), out_fmt.frame_bytes(out_w, out_h)
    total = info.frames
    if job.duration:
        total = int(round(job.duration * info.fps))
    elif job.start:
        total = max(0, total - int(round(job.start * info.fps)))

    host = hardware.host_info()
    depth = job.queue_frames or hardware.queue_depth(in_bytes + out_bytes, host.available_ram)
    n_in, n_out = depth, max(3, depth // 2)
    dec_threads = hardware.decoder_threads(host.logical_cpus)

    say(
        f"{info.path.name}: {w}x{h} {info.codec} {float(info.fps):.3f} fps, {info.pix_fmt}"
        f"{' HDR' if info.is_hdr else ''} -> {out_w}x{out_h} {enc.label} (CQ {job.cq}, {job.preset})"
    )
    say(
        f"Pipe: {in_fmt.name} -> GPU -> {out_fmt.name} | fila RAM: {n_in}+{n_out} quadros "
        f"({(n_in * in_bytes + n_out * out_bytes) / 1024**2:.0f} MB pinned) | decoder threads: {dec_threads}"
    )
    if not in_fmt.yuv:
        say("Aviso: formato de croma incomum; conversão de cor da entrada feita pela CPU (mais lento).")
    if job.start or job.duration:
        end = (job.start or 0) + (job.duration or max(0.0, info.duration - (job.start or 0)))
        say(f"Prévia: trecho {_clock(job.start or 0)} a {_clock(end)} (vídeo tem {_clock(info.duration)})")
    if info.interlaced and not job.deinterlace:
        say("Aviso: vídeo entrelaçado detectado; considere ativar o desentrelaçamento.")
    if info.is_hdr:
        say("Aviso: fonte HDR — os modelos foram treinados em SDR; metadados de cor PQ/HLG são mantidos.")

    job.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = job.output.with_name(job.output.stem + ".partial" + job.output.suffix)
    job_w = dataclasses.replace(job, output=tmp_out)

    device = up.device
    use_cuda = device.type == "cuda"

    def alloc(n: int) -> torch.Tensor:
        t = torch.empty(n, dtype=torch.uint8)
        return t.pin_memory() if use_cuda else t

    free_in: queue.Queue = queue.Queue()
    free_out: queue.Queue = queue.Queue()
    for _ in range(n_in):
        free_in.put(alloc(in_bytes))
    for _ in range(n_out):
        free_out.put(alloc(out_bytes))
    ready_in: queue.Queue = queue.Queue(maxsize=n_in)
    ready_out: queue.Queue = queue.Queue(maxsize=n_out)
    errors: list[BaseException] = []
    _END = object()

    reader = _popen(reader_cmd(info, job, in_fmt, dec_threads), job.priority, stdout=subprocess.PIPE, bufsize=0)
    writer = _popen(writer_cmd(info, job_w, out_w, out_h, out_fmt), job.priority, stdin=subprocess.PIPE, bufsize=0)
    r_err, w_err = _StderrTail(reader), _StderrTail(writer)
    r_err.start()
    w_err.start()

    def read_loop() -> None:
        try:
            assert reader.stdout is not None
            while not cancel.is_set():
                buf = free_in.get()
                mv = memoryview(buf.numpy())
                got = 0
                while got < in_bytes:
                    n = reader.stdout.readinto(mv[got:])
                    if not n:
                        break
                    got += n
                if got < in_bytes:
                    free_in.put(buf)
                    break
                ready_in.put(buf)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            ready_in.put(_END)

    def write_loop() -> None:
        # Nunca sai antes de receber _END: continua reciclando buffers mesmo após erro,
        # para que o laço da GPU jamais fique bloqueado.
        assert writer.stdin is not None
        broken = False
        while True:
            item = ready_out.get()
            if item is _END:
                break
            event, out_buf, in_buf, gpu_events = item
            try:
                if event is not None:
                    event.synchronize()
                if gpu_events is not None:
                    stats.gpu += gpu_events[0].elapsed_time(gpu_events[1]) / 1000.0
                if not broken and not cancel.is_set():
                    t_w = time.perf_counter()
                    writer.stdin.write(memoryview(out_buf.numpy()))
                    stats.encode_wait += time.perf_counter() - t_w
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                broken = True
                cancel.set()
            finally:
                free_in.put(in_buf)
                free_out.put(out_buf)
        try:
            writer.stdin.close()
        except OSError:
            pass

    stats = _StageStats()

    t_read = threading.Thread(target=read_loop, name="uu-reader", daemon=True)
    t_write = threading.Thread(target=write_loop, name="uu-writer", daemon=True)
    t_read.start()
    t_write.start()

    done = 0
    t0 = time.perf_counter()
    last_report = 0.0
    compute = torch.cuda.Stream(device) if use_cuda else None
    copy = torch.cuda.Stream(device) if use_cuda else None
    try:
        with torch.inference_mode():
            while True:
                if cancel.is_set():
                    break
                t_r = time.perf_counter()
                buf = ready_in.get()
                stats.decode_wait += time.perf_counter() - t_r
                if buf is _END:
                    break
                if use_cuda:
                    assert compute is not None and copy is not None
                    # 1) host->device no stream de cópia
                    with torch.cuda.stream(copy):
                        raw_in = buf.to(device, non_blocking=True)
                    compute.wait_stream(copy)
                    raw_in.record_stream(compute)
                    # 2) conversão + modelo no stream de cálculo
                    g0, g1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    with torch.cuda.stream(compute):
                        g0.record(compute)
                        y = up(conv.to_rgb(raw_in).to(up.dtype))
                        raw_out = conv.from_rgb(resize(y, out_h, out_w))
                        g1.record(compute)
                        del y
                    gpu_events = (g0, g1) if done > 0 else None  # 1º quadro inclui build/autotune
                    # 3) device->host no stream de cópia (sobrepõe ao próximo quadro)
                    t_o = time.perf_counter()
                    out_buf = free_out.get()
                    stats.out_wait += time.perf_counter() - t_o
                    copy.wait_stream(compute)
                    raw_out.record_stream(copy)
                    with torch.cuda.stream(copy):
                        out_buf.copy_(raw_out, non_blocking=True)
                        event = torch.cuda.Event()
                        event.record(copy)
                    del raw_in, raw_out
                else:
                    y = up(conv.to_rgb(buf).to(up.dtype))
                    raw_out = conv.from_rgb(resize(y, out_h, out_w))
                    out_buf = free_out.get()
                    out_buf.copy_(raw_out)
                    event = None
                    gpu_events = None
                ready_out.put((event, out_buf, buf, gpu_events))
                done += 1
                now = time.perf_counter()
                if progress and (now - last_report > 0.25 or done == total):
                    last_report = now
                    fps = done / max(1e-6, now - t0)
                    eta = (total - done) / fps if total and fps > 0 else None
                    progress(Progress(done, total, fps, eta))
    except BaseException as exc:  # noqa: BLE001
        errors.append(exc)
        cancel.set()
    finally:
        ready_out.put(_END)
        t_write.join()
        if cancel.is_set():
            reader.kill()
            writer.kill()
        # Drena a fila do leitor até o fim (libera a thread se estiver bloqueada).
        while t_read.is_alive() or not ready_in.empty():
            try:
                item = ready_in.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is _END:
                break
            free_in.put(item)
        t_read.join(timeout=5)
        reader.wait()
        writer.wait()
        r_err.join(timeout=2)
        w_err.join(timeout=2)

    if errors:
        tmp_out.unlink(missing_ok=True)
        err = errors[0]
        detail = w_err.text() or r_err.text()
        if isinstance(err, OSError) and detail:
            raise RuntimeError(f"FFmpeg (encoder) falhou:\n{detail}") from err
        raise err
    if cancel.is_set():
        tmp_out.unlink(missing_ok=True)
        raise Cancelled()
    if reader.returncode not in (0, None) and done == 0:
        tmp_out.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg (decoder) falhou:\n{r_err.text()}")
    if writer.returncode != 0:
        tmp_out.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg (encoder) falhou:\n{w_err.text()}")
    if done == 0:
        tmp_out.unlink(missing_ok=True)
        raise RuntimeError("Nenhum quadro foi lido do vídeo.")

    tmp_out.replace(job.output)
    elapsed = time.perf_counter() - t0
    if progress:
        progress(Progress(done, done, done / max(elapsed, 1e-6), 0))
    say(f"Concluído: {done} quadros em {elapsed:.1f}s ({done / max(elapsed, 1e-6):.2f} fps) -> {job.output}")
    if done > 1 and use_cuda:
        say(stats.report(done))
    return job.output

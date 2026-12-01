import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from universal_upscaler import color, hardware, paths, video
from universal_upscaler.engine import EngineOptions, Upscaler
from universal_upscaler.image import upscale_images
from universal_upscaler.models import LoadedModel

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg não encontrado")


def smooth_rgb(h, w, seed=0):
    g = torch.Generator().manual_seed(seed)
    low = torch.rand(1, 3, h // 16 + 2, w // 16 + 2, generator=g)
    img = torch.nn.functional.interpolate(low, size=(h, w), mode="bicubic", align_corners=False)
    return img.clamp(0.02, 0.98)


def ffmpeg_convert(raw: bytes, w, h, src_fmt, dst_fmt):
    """Referência via swscale. Siting MPEG-2/H.26x ("left"): croma co-situado na horizontal (0),
    centrado na vertical (128). As opções de siting só podem ir no lado YUV: aplicadas ao lado
    RGB, o swscale distorce a conversão."""
    opts = ["in_color_matrix=bt709", "out_color_matrix=bt709"]
    for side, fmt in (("in", src_fmt), ("out", dst_fmt)):
        if fmt.startswith("rgb"):
            opts.append(f"{side}_range=pc")
        else:
            opts += [f"{side}_range=tv", f"{side}_h_chr_pos=0", f"{side}_v_chr_pos=128"]
    vf = "scale=" + ":".join(opts) + ":flags=bicubic+accurate_rnd+full_chroma_int+full_chroma_inp"
    res = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", src_fmt, "-s", f"{w}x{h}", "-i", "-",
         "-vf", vf, "-pix_fmt", dst_fmt, "-f", "rawvideo", "-"],
        input=raw, capture_output=True, check=True,
    )  # fmt: skip
    return res.stdout


# ------------------------------------------------------------------ cor
def test_frame_bytes():
    assert color.NV12.frame_bytes(1920, 1080) == 1920 * 1080 * 3 // 2
    assert color.P010.frame_bytes(3840, 2160) == 3840 * 2160 * 3
    assert color.NV12.frame_bytes(5, 3) == 15 + 2 * 3 * 2
    assert color.RGB48.frame_bytes(4, 4) == 96


@pytest.mark.parametrize("fmt", [color.NV12, color.P010])
@pytest.mark.parametrize("h,w", [(64, 96), (33, 47)])
@pytest.mark.parametrize("matrix", ["bt709", "bt601", "bt2020"])
def test_yuv_roundtrip(fmt, h, w, matrix):
    rgb = smooth_rgb(h, w)
    raw = color.rgb_to_yuv(rgb, fmt, matrix)
    assert raw.dtype == torch.uint8 and raw.numel() == fmt.frame_bytes(w, h)
    back = color.yuv_to_rgb(raw, w, h, fmt, matrix)
    err = (back - rgb).abs()
    assert float(err.mean()) < 3 / 255
    assert float(err.max()) < 12 / 255


@pytest.mark.parametrize("fmt", [color.NV12, color.P010])
def test_yuv_roundtrip_flat_and_gradients(fmt):
    h, w = 32, 48
    tint = torch.tensor([1.0, 0.5, 0.2]).view(1, 3, 1, 1)
    cases = [
        torch.tensor([0.3, 0.6, 0.2]).view(1, 3, 1, 1).expand(1, 3, h, w),
        torch.linspace(0.1, 0.9, w).view(1, 1, 1, w).expand(1, 3, h, w) * tint,
        torch.linspace(0.1, 0.9, h).view(1, 1, h, 1).expand(1, 3, h, w) * tint,
    ]
    q = 1 / ((1 << fmt.bits) - 1)
    for rgb in cases:
        rgb = rgb.contiguous()
        back = color.yuv_to_rgb(color.rgb_to_yuv(rgb, fmt, "bt709"), w, h, fmt, "bt709")
        err = (back - rgb).abs()
        assert float(err.mean()) < 1.5 * q * (255 * q if fmt.bits > 8 else 1) + 1e-3
        assert float(err.max()) < 3 / 255


def linear_rgb(h, w):
    """Gradiente linear em x e y (diferente por canal): todos os filtros de croma simétricos
    concordam no interior, então a comparação valida matriz, faixa, siting e layout dos planos."""
    yy = torch.linspace(0, 1, h).view(1, h, 1)
    xx = torch.linspace(0, 1, w).view(1, 1, w)
    a = torch.tensor([0.15, 0.55, 0.80]).view(3, 1, 1)
    bx = torch.tensor([0.70, -0.30, -0.25]).view(3, 1, 1)
    by = torch.tensor([0.10, 0.35, -0.50]).view(3, 1, 1)
    return (a + bx * xx + by * yy).clamp(0, 1).unsqueeze(0)


@needs_ffmpeg
def test_encode_matches_ffmpeg():
    h, w = 64, 96
    rgb8 = (linear_rgb(h, w)[0].permute(1, 2, 0) * 255).round().to(torch.uint8).contiguous()
    ref = np.frombuffer(ffmpeg_convert(rgb8.numpy().tobytes(), w, h, "rgb24", "nv12"), np.uint8)
    ours = color.rgb_to_yuv(rgb8.permute(2, 0, 1)[None].float() / 255, color.NV12, "bt709").numpy()
    ly = w * h
    assert np.abs(ours[:ly].astype(int) - ref[:ly].astype(int)).max() <= 1
    d = np.abs(ours[ly:].astype(int) - ref[ly:].astype(int)).reshape(h // 2, w // 2, 2)[2:-2, 2:-2]
    assert d.max() <= 1


@needs_ffmpeg
@pytest.mark.parametrize("fmt,rgbfmt,maxv", [(color.NV12, "rgb24", 255), (color.P010, "rgb48le", 65535)])
def test_decode_matches_ffmpeg(fmt, rgbfmt, maxv):
    h, w = 64, 96
    src = linear_rgb(h, w)
    raw = color.rgb_to_yuv(src, fmt, "bt709").numpy().tobytes()
    dtype = np.uint16 if maxv > 255 else np.uint8
    ref = np.frombuffer(ffmpeg_convert(raw, w, h, fmt.name, rgbfmt), dtype).reshape(h, w, 3)
    ref = ref.astype(np.float32) / maxv
    ours = color.yuv_to_rgb(torch.frombuffer(bytearray(raw), dtype=torch.uint8), w, h, fmt, "bt709")
    ours = ours[0].permute(1, 2, 0).numpy()
    assert np.abs(ours - ref)[4:-4, 4:-4].max() < 1.5 / 255
    # reconstrução da fonte: limitada só pela quantização
    assert np.abs(ours - src[0].permute(1, 2, 0).numpy())[4:-4, 4:-4].max() < 2.0 / 255


@pytest.mark.parametrize("fmt", [color.RGB24, color.RGB48])
def test_rgb_packed_roundtrip(fmt):
    h, w = 5, 7
    if fmt.bits > 8:
        vals = torch.randint(0, 65536, (h * w * 3,), dtype=torch.int32)
        vals[0], vals[1] = 65535, 40000
        raw = vals.to(torch.int16).view(torch.uint8)
    else:
        raw = torch.randint(0, 256, (h * w * 3,), dtype=torch.uint8)
    x = color.rgb_packed_to_tensor(raw.clone(), w, h, fmt)
    assert torch.equal(color.tensor_to_rgb_packed(x, fmt), raw)


# ------------------------------------------------------------------ hardware
def test_hardware_profile_ryzen_5500():
    info = hardware.HostInfo("AMD Ryzen 5 5500 6-Core Processor", 12, 32 * 1024**3, 24 * 1024**3)
    assert info.is_ryzen_5500
    assert not hardware.HostInfo("AMD Ryzen 5 5500U with Radeon Graphics", 12, 1, 1).is_ryzen_5500
    assert hardware.torch_threads(12) == 4
    assert hardware.decoder_threads(12) == 6
    assert hardware.image_workers(12) == 5
    # 1080p NV12 + 4K P010 ~ 28 MB por quadro; 24 GB livres -> limitado pelo teto de 3 GB
    q = hardware.queue_depth(28 * 1024**2, info.available_ram)
    assert hardware.MIN_QUEUE <= q <= hardware.MAX_QUEUE and q * 28 * 1024**2 <= hardware.MAX_QUEUE_RAM
    assert hardware.queue_depth(28 * 1024**2, 1024**3) == hardware.MIN_QUEUE


def test_host_info_runs():
    info = hardware.host_info()
    assert info.logical_cpus >= 1 and info.total_ram > 0


# ------------------------------------------------------------------ pipelines
class Up2(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 1)
        nn.init.dirac_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        return nn.functional.interpolate(self.conv(x), scale_factor=2, mode="nearest")


def cpu_upscaler():
    lm = LoadedModel(Up2(), 2, "Compact", "test", True, 1, 1, "test")
    return Upscaler(lm, EngineOptions(device="cpu", half=False, backend="pytorch"))


def test_image_pipeline(tmp_path):
    items = []
    Image.fromarray(np.random.randint(0, 255, (20, 30, 3), np.uint8)).save(tmp_path / "a.png")
    rgba = np.random.randint(0, 255, (16, 16, 4), np.uint8)
    rgba[..., 3] = 77
    Image.fromarray(rgba, "RGBA").save(tmp_path / "b.png")
    Image.fromarray(np.random.randint(0, 255, (10, 12, 3), np.uint8)).save(tmp_path / "c.jpg")
    (tmp_path / "bad.png").write_bytes(b"not an image")
    for name in ["a.png", "b.png", "c.jpg", "bad.png"]:
        items.append((tmp_path / name, tmp_path / "out" / f"{Path(name).stem}_up.png"))
    errors = []
    fails = upscale_images(cpu_upscaler(), items, workers=3, on_error=lambda s, e: errors.append(s))
    assert fails == 1 and errors == [tmp_path / "bad.png"]
    assert Image.open(tmp_path / "out/a_up.png").size == (60, 40)
    b = Image.open(tmp_path / "out/b_up.png")
    assert b.mode == "RGBA" and b.size == (32, 32)
    assert (np.asarray(b)[..., 3] == 77).all()  # alfa preservado
    assert not list((tmp_path / "out").glob("*.partial.*"))


def make_video(path: Path, w=64, h=48, frames=24, pix_fmt="yuv420p", codec="libx264"):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate=24",
         "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
         "-frames:v", str(frames), "-t", str(frames / 24), "-c:v", codec, "-pix_fmt", pix_fmt,
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
         "-c:a", "aac", "-shortest", str(path)],
        check=True, capture_output=True,
    )  # fmt: skip


@pytest.fixture
def cpu_encoders(monkeypatch):
    monkeypatch.setitem(video.ENCODERS, "t264", video.EncoderSpec("libx264", "x264 teste", False, 4096))
    monkeypatch.setitem(video.ENCODERS, "t265", video.EncoderSpec("libx265", "x265 teste", True, 8192))
    monkeypatch.setattr(paths, "available_encoders", lambda: frozenset({"libx264", "libx265"}))


def streams(path: Path) -> list[dict]:
    import json

    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-count_frames", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    return json.loads(out)["streams"]


@needs_ffmpeg
@pytest.mark.parametrize(
    "src_fmt,src_codec,enc,expect_pix",
    [("yuv420p", "libx264", "t264", "yuv420p"), ("yuv420p10le", "libx265", "t265", "yuv420p10le"), ("yuv444p", "libx264", "t264", "yuv420p")],
)
def test_video_end_to_end(tmp_path, cpu_encoders, src_fmt, src_codec, enc, expect_pix):
    src = tmp_path / "src.mkv"
    make_video(src, pix_fmt=src_fmt, codec=src_codec)
    info = video.probe(src)
    assert video.input_format(info) == (
        color.RGB24 if src_fmt == "yuv444p" else color.P010 if "10" in src_fmt else color.NV12
    )
    dst = tmp_path / "out.mkv"
    seen = []
    job = video.VideoJob(src, dst, encoder=enc, cq=20, hw_decode=False, queue_frames=4)
    video.upscale_video(cpu_upscaler(), job, progress=seen.append)
    st = streams(dst)
    v = next(s for s in st if s["codec_type"] == "video")
    assert (v["width"], v["height"]) == (128, 96)
    assert int(v["nb_read_frames"]) == 24
    assert v["pix_fmt"].replace("p010le", "yuv420p10le") == expect_pix
    assert v.get("color_space") == "bt709"
    assert any(s["codec_type"] == "audio" for s in st)
    assert seen and seen[-1].done == 24
    assert not (tmp_path / "out.partial.mkv").exists()


@needs_ffmpeg
def test_video_target_height_and_trim(tmp_path, cpu_encoders):
    src = tmp_path / "src.mp4"
    make_video(src, w=80, h=60, frames=48)
    dst = tmp_path / "out.mp4"
    job = video.VideoJob(src, dst, encoder="t264", target_height=90, start=0.5, duration=1.0, hw_decode=False)
    video.upscale_video(cpu_upscaler(), job)
    v = next(s for s in streams(dst) if s["codec_type"] == "video")
    assert (v["width"], v["height"]) == (120, 90)
    assert abs(int(v["nb_read_frames"]) - 24) <= 1


@needs_ffmpeg
def test_video_cancel_cleans_up(tmp_path, cpu_encoders):
    src = tmp_path / "src.mkv"
    make_video(src, frames=96)
    dst = tmp_path / "out.mkv"
    cancel = threading.Event()

    def prog(p):
        if p.done >= 1:
            cancel.set()

    job = video.VideoJob(src, dst, encoder="t264", hw_decode=False, queue_frames=4)
    with pytest.raises(video.Cancelled):
        video.upscale_video(cpu_upscaler(), job, progress=prog, cancel=cancel)
    assert not dst.exists() and not (tmp_path / "out.partial.mkv").exists()


@needs_ffmpeg
def test_encoder_failure_is_reported(tmp_path, monkeypatch, cpu_encoders):
    src = tmp_path / "src.mkv"
    make_video(src)
    job = video.VideoJob(src, tmp_path / "out.mkv", encoder="t264", hw_decode=False, extra_encoder_args=["-crf", "banana"])
    with pytest.raises(RuntimeError, match="FFmpeg"):
        video.upscale_video(cpu_upscaler(), job)
    assert not (tmp_path / "out.mkv").exists()


@needs_ffmpeg
def test_preview_start_after_end_is_recentred(tmp_path, cpu_encoders):
    src = tmp_path / "curto.mkv"
    make_video(src, frames=48)  # 2 s
    dst = tmp_path / "out.mkv"
    logs = []
    job = video.VideoJob(src, dst, encoder="t264", start=120, duration=1.0, hw_decode=False, queue_frames=4)
    video.upscale_video(cpu_upscaler(), job, log_fn=logs.append)
    v = next(s for s in streams(dst) if s["codec_type"] == "video")
    assert abs(int(v["nb_read_frames"]) - 24) <= 1
    assert any("passa do fim" in m for m in logs)

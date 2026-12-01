"""Upscale de imagens (PNG, JPG, WebP, BMP, TIFF...). Canal alfa é preservado.

Para pastas, o trabalho é dividido em pipeline: vários threads da CPU decodificam
as próximas imagens e comprimem (PNG/WebP/JPG) as já processadas enquanto a GPU
faz o upscale — no Ryzen 5 5500 a compressão PNG de 4K seria o gargalo se
rodasse em série.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image

from . import hardware
from .engine import Upscaler, resize

log = logging.getLogger(__name__)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}


@dataclass
class DecodedImage:
    src: Path
    rgb: np.ndarray  # HxWx3 float32 [0,1]
    alpha: np.ndarray | None  # HxW float32 [0,1]


@dataclass
class UpscaledImage:
    rgb: np.ndarray  # HxWx3 uint8
    alpha: np.ndarray | None  # HxW uint8


def _target(w: int, h: int, scale: int, target_height: int | None, target_scale: float | None) -> tuple[int, int]:
    if target_height:
        return round(w * target_height / h), int(target_height)
    if target_scale:
        return round(w * target_scale), round(h * target_scale)
    return w * scale, h * scale


def load_image(src: Path) -> DecodedImage:
    """Etapa de CPU: decodifica e normaliza."""
    with Image.open(src) as img:
        img.load()
        has_alpha = img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info)
        if img.mode in ("I;16", "I;16B", "I") and not has_alpha:
            gray = np.asarray(img, dtype=np.float32) / 65535.0
            return DecodedImage(src, np.repeat(gray[..., None], 3, axis=2), None)
        if has_alpha:
            rgba = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
            return DecodedImage(src, np.ascontiguousarray(rgba[..., :3]), np.ascontiguousarray(rgba[..., 3]))
        return DecodedImage(src, np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0, None)


@torch.inference_mode()
def gpu_upscale(
    up: Upscaler, img: DecodedImage, target_height: int | None = None, target_scale: float | None = None
) -> UpscaledImage:
    """Etapa de GPU."""
    h, w = img.rgb.shape[:2]
    out_w, out_h = _target(w, h, up.scale, target_height, target_scale)
    x = torch.from_numpy(img.rgb).to(up.device, non_blocking=True).permute(2, 0, 1).unsqueeze(0)
    y = resize(up(x.to(up.dtype)), out_h, out_w)
    rgb = y[0].float().clamp_(0, 1).permute(1, 2, 0).mul_(255).round_().to(torch.uint8).cpu().numpy()
    alpha = None
    if img.alpha is not None:
        a = torch.from_numpy(img.alpha).to(up.device)
        a = resize(a[None, None], out_h, out_w)[0, 0].clamp_(0, 1).mul_(255).round_().to(torch.uint8)
        alpha = a.cpu().numpy()
    return UpscaledImage(rgb, alpha)


def save_image(res: UpscaledImage, dst: Path, quality: int = 95) -> Path:
    """Etapa de CPU: compressão e gravação."""
    result = Image.fromarray(res.rgb, "RGB")
    if res.alpha is not None:
        result.putalpha(Image.fromarray(res.alpha, "L"))
    dst.parent.mkdir(parents=True, exist_ok=True)
    ext = dst.suffix.lower()
    tmp = dst.with_name(dst.stem + ".partial" + dst.suffix)
    fmt = {".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP", ".png": "PNG"}.get(ext)
    if fmt == "JPEG":
        result.convert("RGB").save(tmp, fmt, quality=quality, subsampling=0, optimize=True)
    elif fmt == "WEBP":
        result.save(tmp, fmt, quality=quality, method=4)
    elif fmt == "PNG":
        result.save(tmp, fmt, compress_level=6)
    else:
        result.save(tmp)
    tmp.replace(dst)
    return dst


def upscale_image(up: Upscaler, src: Path, dst: Path, target_height=None, target_scale=None, quality: int = 95) -> Path:
    return save_image(gpu_upscale(up, load_image(src), target_height, target_scale), dst, quality)


def upscale_images(
    up: Upscaler,
    items: list[tuple[Path, Path]],
    target_height: int | None = None,
    target_scale: float | None = None,
    quality: int = 95,
    cancel: threading.Event | None = None,
    on_done: Callable[[Path, Path], None] | None = None,
    on_error: Callable[[Path, BaseException], None] | None = None,
    workers: int | None = None,
) -> int:
    """Processa várias imagens em pipeline CPU<->GPU. Retorna o número de falhas."""
    cancel = cancel or threading.Event()
    n_workers = workers or hardware.image_workers(hardware.host_info().logical_cpus)
    prefetch = max(2, n_workers // 2)
    failures = 0
    with ThreadPoolExecutor(n_workers, thread_name_prefix="uu-img") as pool:
        loads: deque[tuple[Path, Path, Future]] = deque()
        saves: deque[tuple[Path, Future]] = deque()
        it = iter(items)

        def fill() -> None:
            while len(loads) < prefetch:
                nxt = next(it, None)
                if nxt is None:
                    return
                loads.append((nxt[0], nxt[1], pool.submit(load_image, nxt[0])))

        def drain(limit: int) -> None:
            nonlocal failures
            while len(saves) > limit:
                src, fut = saves.popleft()
                try:
                    dst = fut.result()
                    if on_done:
                        on_done(src, dst)
                except Exception as exc:  # noqa: BLE001
                    failures += 1
                    if on_error:
                        on_error(src, exc)

        fill()
        while loads and not cancel.is_set():
            src, dst, fut = loads.popleft()
            fill()
            try:
                up_img = gpu_upscale(up, fut.result(), target_height, target_scale)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:  # noqa: BLE001
                failures += 1
                if on_error:
                    on_error(src, exc)
                continue
            saves.append((src, pool.submit(save_image, up_img, dst, quality)))
            drain(n_workers)  # limita a RAM usada por imagens aguardando compressão
        drain(0)
    return failures

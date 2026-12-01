"""Conversão de cor YUV <-> RGB na GPU.

Motivação (Ryzen 5 5500 + RTX 4060): o 5500 só tem PCIe 3.0, e a RTX 4060 usa
8 pistas -> ~7,9 GB/s. Trafegar NV12/P010 (1,5 amostra/pixel) em vez de RGB
(3 amostras/pixel) corta pela metade o volume na barra PCIe, e fazer a conversão
na GPU elimina o swscale do FFmpeg, que em 4K consumiria vários núcleos da CPU.

Formatos usados nos pipes (os mesmos nativos do NVDEC/NVENC):
  nv12   : Y 8-bit + plano UV intercalado, 4:2:0
  p010le : Y 16-bit (10 bits úteis nos bits altos) + UV intercalado, 4:2:0
Siting de croma MPEG-2/H.26x ("left"): co-situado na horizontal, centrado na vertical.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

#: Coeficientes (Kr, Kb) de cada matriz.
MATRICES = {
    "bt601": (0.299, 0.114),
    "bt709": (0.2126, 0.0722),
    "bt2020": (0.2627, 0.0593),
}


@dataclass(frozen=True)
class PipeFormat:
    name: str  # nome do pix_fmt do FFmpeg
    yuv: bool
    bits: int

    @property
    def bytes_per_sample(self) -> int:
        return 2 if self.bits > 8 else 1

    def frame_bytes(self, w: int, h: int) -> int:
        if self.yuv:
            cw, ch = math.ceil(w / 2), math.ceil(h / 2)
            return (w * h + 2 * cw * ch) * self.bytes_per_sample
        return w * h * 3 * self.bytes_per_sample


NV12 = PipeFormat("nv12", True, 8)
P010 = PipeFormat("p010le", True, 10)
RGB24 = PipeFormat("rgb24", False, 8)
RGB48 = PipeFormat("rgb48le", False, 16)


def _levels(bits: int, full_range: bool) -> tuple[float, float, float, float]:
    """(offset Y, escala Y, offset C, escala C)."""
    if full_range:
        m = float((1 << bits) - 1)
        return 0.0, m, float(1 << (bits - 1)), m
    k = float(1 << (bits - 8))
    return 16 * k, 219 * k, 128 * k, 224 * k


def _u16(raw: torch.Tensor) -> torch.Tensor:
    """bytes little-endian -> valores 0..65535 (int32), sem depender de torch.uint16."""
    return raw.view(torch.int16).to(torch.int32) & 0xFFFF


# ---------------------------------------------------------------------- entrada
def upsample_chroma(c: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """[N,ch,cw] -> [N,h,w]. Vertical: bilinear centrado. Horizontal: co-situado."""
    ch, cw = c.shape[-2:]
    c = F.interpolate(c[None], size=(2 * ch, cw), mode="bilinear", align_corners=False)[0]
    nxt = torch.cat([c[..., 1:], c[..., -1:]], dim=-1)
    c = torch.stack([c, (c + nxt) * 0.5], dim=-1).reshape(c.shape[0], 2 * ch, 2 * cw)
    return c[:, :h, :w]


def yuv_to_rgb(raw: torch.Tensor, w: int, h: int, fmt: PipeFormat, matrix: str, full_range: bool = False) -> torch.Tensor:
    """Buffer NV12/P010 (uint8, já na GPU) -> [1,3,H,W] float32 em [0,1]."""
    cw, ch = math.ceil(w / 2), math.ceil(h / 2)
    if fmt.bits > 8:
        v = _u16(raw) >> 6
    else:
        v = raw.to(torch.int32)
    y = v[: w * h].view(h, w).to(torch.float32)
    uv = v[w * h : w * h + 2 * cw * ch].view(ch, cw, 2).permute(2, 0, 1).to(torch.float32)
    yo, ys, co, cs = _levels(fmt.bits, full_range)
    y = (y - yo) / ys
    uv = upsample_chroma((uv - co) / cs, h, w)
    kr, kb = MATRICES[matrix]
    kg = 1.0 - kr - kb
    cb, cr = uv[0], uv[1]
    r = y + (2.0 * (1.0 - kr)) * cr
    b = y + (2.0 * (1.0 - kb)) * cb
    g = (y - kr * r - kb * b) / kg
    return torch.stack([r, g, b]).clamp_(0.0, 1.0).unsqueeze(0)


# ---------------------------------------------------------------------- saída
def downsample_chroma(c: torch.Tensor) -> torch.Tensor:
    """[1,2,H,W] -> [1,2,ceil(H/2),ceil(W/2)] com filtro [1,2,1]/4 (horiz.) x [1,1]/2 (vert.)."""
    h, w = c.shape[-2:]
    k = torch.tensor([[0.25, 0.5, 0.25]], dtype=c.dtype, device=c.device)
    k = (torch.tensor([[0.5], [0.5]], dtype=c.dtype, device=c.device) @ k).expand(2, 1, 2, 3).contiguous()
    c = F.pad(c, (1, 1 + w % 2, 0, h % 2), mode="replicate")
    return F.conv2d(c, k, stride=2, groups=2)


def rgb_to_yuv(rgb: torch.Tensor, fmt: PipeFormat, matrix: str) -> torch.Tensor:
    """[1,3,H,W] em [0,1] -> buffer contíguo NV12/P010 (uint8) em faixa limitada (TV)."""
    rgb = rgb.float().clamp(0.0, 1.0)
    r, g, b = rgb[0, 0], rgb[0, 1], rgb[0, 2]
    kr, kb = MATRICES[matrix]
    kg = 1.0 - kr - kb
    y = kr * r + kg * g + kb * b
    cb = (b - y) / (2.0 * (1.0 - kb))
    cr = (r - y) / (2.0 * (1.0 - kr))
    c = downsample_chroma(torch.stack([cb, cr])[None])[0]
    yo, ys, co, cs = _levels(fmt.bits, False)
    top = float((1 << fmt.bits) - 1)
    yq = (y * ys + yo).round_().clamp_(0, top).to(torch.int32)
    cq = (c * cs + co).round_().clamp_(0, top).to(torch.int32)
    uv = cq.permute(1, 2, 0).reshape(-1)  # U0 V0 U1 V1 ...
    planes = torch.cat([yq.reshape(-1), uv])
    if fmt.bits > 8:
        return (planes << 6).to(torch.int16).view(torch.uint8)
    return planes.to(torch.uint8)


# ---------------------------------------------------------------------- RGB empacotado
def rgb_packed_to_tensor(raw: torch.Tensor, w: int, h: int, fmt: PipeFormat) -> torch.Tensor:
    if fmt.bits > 8:
        x = _u16(raw).view(h, w, 3).to(torch.float32).div_(65535.0)
    else:
        x = raw.view(h, w, 3).to(torch.float32).div_(255.0)
    return x.permute(2, 0, 1).unsqueeze(0)


def tensor_to_rgb_packed(y: torch.Tensor, fmt: PipeFormat) -> torch.Tensor:
    y = y[0].float().clamp(0.0, 1.0).permute(1, 2, 0)
    if fmt.bits > 8:
        return y.mul(65535.0).round_().to(torch.int32).to(torch.int16).contiguous().view(-1).view(torch.uint8)
    return y.mul(255.0).round_().to(torch.uint8).contiguous().view(-1)

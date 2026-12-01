"""Motor de inferência otimizado para RTX 4060 (Ada Lovelace, sm_89, 8 GB).

Otimizações:
* FP16 nos Tensor Cores + memória ``channels_last`` (o layout HWC dos quadros já é
  channels_last, então a conversão é gratuita).
* ``cudnn.benchmark`` + formas SEMPRE fixas: o quadro inteiro (ou cada bloco) é
  preenchido até um tamanho constante, então o autotuning do cuDNN/TensorRT é feito
  uma única vez por vídeo.
* Tiling com contexto (padding) descartado — sem costuras visíveis — e blocos
  processados em lote.
* Ajuste automático de VRAM: em caso de falta de memória o plano é reduzido
  (quadro inteiro -> blocos -> lote menor -> blocos menores) e memorizado.
* Backend TensorRT opcional (engines de forma fixa, em cache).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from typing import Callable

import torch
import torch.nn.functional as F

from . import trt_backend
from .errors import Cancelled
from .models import LoadedModel

log = logging.getLogger(__name__)

LogFn = Callable[[str], None]


@dataclass(frozen=True)
class ArchProfile:
    #: Maior área (pixels de entrada) processada como quadro inteiro numa GPU de 8 GB.
    full_frame_pixels: int
    tile: int
    tile_batch: int


# Valores medidos/estimados para 8 GB em FP16 (escalam com a VRAM disponível).
ARCH_PROFILES: dict[str, ArchProfile] = {
    "Compact": ArchProfile(full_frame_pixels=1920 * 1088, tile=768, tile_batch=1),
    "ESRGAN": ArchProfile(full_frame_pixels=640 * 480, tile=512, tile_batch=2),
}
DEFAULT_PROFILE = ArchProfile(full_frame_pixels=512 * 512, tile=384, tile_batch=1)
MIN_TILE = 64


@dataclass
class EngineOptions:
    backend: str = "auto"  # "auto" | "tensorrt" | "pytorch"
    tile: int | None = None  # None = automático, 0 = quadro inteiro, N = blocos NxN
    tile_pad: int = 16
    tile_batch: int | None = None
    compile: bool = False  # torch.compile (requer triton-windows)
    #: Engine TensorRT dinâmica (uma por modelo, qualquer resolução) ou fixa (uma por resolução).
    #: None = automático: fixa para modelos compactos (constroem em ~30 s e rodam mais rápido
    #: sem a folga de memória da faixa dinâmica), dinâmica para os pesados (minutos de build).
    trt_dynamic: bool | None = None
    device: str = "cuda"
    half: bool = True


@dataclass(frozen=True)
class Plan:
    tile_h: int  # 0 = quadro inteiro
    tile_w: int
    batch: int

    @property
    def full(self) -> bool:
        return self.tile_h == 0

    def describe(self) -> str:
        if self.full:
            return f"quadro inteiro (lote {self.batch})"
        return f"blocos {self.tile_w}x{self.tile_h} (lote {self.batch})"


def configure_torch() -> None:
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def _ceil_to(v: int, m: int) -> int:
    return int(math.ceil(v / m) * m)


class Upscaler:
    def __init__(self, model: LoadedModel, opts: EngineOptions | None = None, log_fn: LogFn | None = None):
        self.opts = opts or EngineOptions()
        self.model = model
        self.scale = model.scale
        self.say = log_fn or log.info
        self.device = torch.device(self.opts.device)
        is_cuda = self.device.type == "cuda"
        self.dtype = torch.float16 if (self.opts.half and is_cuda and model.supports_half) else torch.float32

        # Alinhamento das dimensões: múltiplo exigido pela arquitetura e 8 (Tensor Cores).
        self.align = math.lcm(model.multiple_of, 8)
        self.profile = ARCH_PROFILES.get(model.arch, DEFAULT_PROFILE)
        if is_cuda:
            vram_gb = torch.cuda.get_device_properties(self.device).total_memory / 1024**3
            factor = max(0.5, min(2.0, vram_gb / 8.0))
            self.profile = replace(self.profile, full_frame_pixels=int(self.profile.full_frame_pixels * factor))

        net = model.module.to(self.device, dtype=self.dtype).eval()
        if is_cuda:
            net = net.to(memory_format=torch.channels_last)
        for p in net.parameters():
            p.requires_grad_(False)
        self.net = net
        self._torch_fn = net
        if self.opts.compile and is_cuda:
            try:
                self._torch_fn = torch.compile(net, dynamic=False)
                self.say("torch.compile ativado.")
            except Exception as exc:  # noqa: BLE001
                self.say(f"torch.compile indisponível ({exc}); seguindo sem compilar.")

        self.backend = self._resolve_backend(is_cuda)
        self._trt: dict[tuple[int, ...], trt_backend.TrtRunner] = {}
        self._trt_dyn: trt_backend.TrtRunner | None = None
        #: Evento de cancelamento (definido pela sessão) — interrompe a construção de engines.
        self.cancel = None
        self._plans: dict[tuple[int, int], Plan] = {}

    # ------------------------------------------------------------------ backend
    def _resolve_backend(self, is_cuda: bool) -> str:
        want = self.opts.backend
        if want == "pytorch" or not is_cuda:
            return "pytorch"
        if trt_backend.is_available():
            return "tensorrt"
        if want == "tensorrt":
            self.say("TensorRT não está instalado; usando PyTorch (CUDA).")
        return "pytorch"

    def trt_range(self, opt: tuple[int, int, int, int]) -> "trt_backend.ShapeRange":
        """Faixa da engine dinâmica: cobre quadro inteiro e blocos do perfil desta arquitetura."""
        prof = self.profile
        pad = _ceil_to(max(0, self.opts.tile_pad), self.align)
        tile = _ceil_to(self.opts.tile or prof.tile, self.align) + 2 * pad
        # Faixa justa: um quadro 16:9 dentro do limite de pixels do perfil, na orientação do
        # primeiro quadro. Faixas folgadas fazem o TensorRT reservar VRAM para o pior caso e
        # descartar as táticas mais rápidas numa GPU de 8 GB.
        long_side = _ceil_to(math.isqrt(prof.full_frame_pixels * 16 // 9), self.align)
        short_side = _ceil_to(math.ceil(prof.full_frame_pixels / long_side), self.align)
        long_side = max(long_side, tile, max(opt[2], opt[3]))
        short_side = max(short_side, tile, min(opt[2], opt[3]))
        h, w = (short_side, long_side) if opt[2] <= opt[3] else (long_side, short_side)
        batch = max(opt[0], self.opts.tile_batch or prof.tile_batch)
        lo = max(self.align, self.model.minimum)
        return trt_backend.ShapeRange((1, 3, lo, lo), tuple(opt), (batch, 3, h, w))

    @property
    def trt_opt_level(self) -> int:
        # Compactos constroem rápido: vale buscar mais táticas (nível 5). Pesados: padrão 3.
        return 5 if self.model.arch == "Compact" else 3

    @property
    def trt_dynamic(self) -> bool:
        if self.opts.trt_dynamic is not None:
            return self.opts.trt_dynamic
        return self.model.arch != "Compact"

    def _run_net(self, x: torch.Tensor) -> torch.Tensor:
        if self.backend == "tensorrt":
            shape = tuple(x.shape)
            runner = self._trt.get(shape)
            if runner is None and self._trt_dyn is not None and self._trt_dyn.accepts(shape):
                runner = self._trt_dyn
            if runner is None:
                try:
                    key = f"{self.model.arch}-{self.model.fingerprint}"
                    if self.trt_dynamic and self._trt_dyn is None:
                        rng = self.trt_range(shape)
                        runner = trt_backend.TrtRunner(
                            self.net, self.dtype, rng, key, self.say, self.cancel, self.trt_opt_level
                        )
                        self._trt_dyn = runner
                    else:  # fora da faixa dinâmica (ou modo estático): engine só para esta forma
                        rng = trt_backend.ShapeRange.fixed(shape)
                        runner = trt_backend.TrtRunner(
                            self.net, self.dtype, rng, key, self.say, self.cancel, self.trt_opt_level
                        )
                        self._trt[shape] = runner
                except (torch.cuda.OutOfMemoryError, Cancelled):
                    raise
                except Exception as exc:  # noqa: BLE001
                    self.say(f"TensorRT falhou ({exc}); alternando para PyTorch (CUDA).")
                    self.backend = "pytorch"
                    return self._run_net(x)
            return runner(x)
        if self.device.type == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
        try:
            return self._torch_fn(x)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:  # noqa: BLE001
            if self._torch_fn is self.net:
                raise
            self.say(f"torch.compile falhou ({exc}); seguindo sem compilar.")
            self._torch_fn = self.net
            return self.net(x)

    # ------------------------------------------------------------------ planos
    def initial_plan(self, h: int, w: int) -> Plan:
        tile = self.opts.tile
        prof = self.profile
        batch = self.opts.tile_batch or prof.tile_batch
        if tile == 0 or (tile is None and h * w <= prof.full_frame_pixels):
            return Plan(0, 0, 1)
        size = tile or prof.tile
        return self._tile_plan(h, w, size, batch)

    def _tile_plan(self, h: int, w: int, size: int, batch: int) -> Plan:
        """Blocos de no máximo `size`, dimensionados para dividir a imagem por igual.

        Ex.: 1080x1920 com size 512 -> grade 3x4 de 360x480 (sem sobra), em vez de
        512x512 cobrindo 1536x2048 (52% de processamento desperdiçado).
        """
        size = max(MIN_TILE, _ceil_to(size, self.align))

        def fit(dim: int) -> int:
            n = math.ceil(dim / size)
            return max(min(MIN_TILE, _ceil_to(dim, self.align)), _ceil_to(math.ceil(dim / n), self.align))

        return Plan(fit(h), fit(w), max(1, batch))

    def _shrink(self, plan: Plan, h: int, w: int) -> Plan:
        if plan.full:
            size = min(self.profile.tile, max(h, w) // 2)
            return self._tile_plan(h, w, size, self.opts.tile_batch or self.profile.tile_batch)
        if plan.batch > 1:
            return replace(plan, batch=plan.batch // 2)
        size = max(plan.tile_h, plan.tile_w) // 2
        if size < MIN_TILE:
            raise torch.cuda.OutOfMemoryError(
                "VRAM insuficiente mesmo com blocos mínimos. Feche outros programas que usam a GPU."
            )
        return self._tile_plan(h, w, size, 1)

    # ------------------------------------------------------------------ execução
    @torch.inference_mode()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B,3,H,W] em [0,1] no dispositivo. Retorna [B,3,H*s,W*s] (mesmo dtype)."""
        h, w = x.shape[-2:]
        plan = self._plans.get((h, w)) or self.initial_plan(h, w)
        x = x.to(self.dtype)
        while True:
            oom = False
            try:
                y = self._run(x, plan)
            except torch.cuda.OutOfMemoryError:
                oom = True
            if not oom:
                if (h, w) not in self._plans:
                    self.say(f"Plano de execução [{self.backend}]: {plan.describe()} para {w}x{h}.")
                self._plans[(h, w)] = plan
                return y
            # fora do bloco except para liberar as referências do traceback
            torch.cuda.empty_cache()
            new_plan = self._shrink(plan, h, w)
            self.say(f"VRAM insuficiente com {plan.describe()}; tentando {new_plan.describe()}.")
            plan = new_plan

    def _batched(self, chunk: torch.Tensor, batch: int) -> torch.Tensor:
        """Executa a rede; com TensorRT completa o lote para manter a forma fixa."""
        n = chunk.shape[0]
        if self.backend == "tensorrt" and n < batch:
            pad = chunk.new_zeros((batch - n, *chunk.shape[1:]))
            chunk = torch.cat([chunk, pad])
        return self._run_net(chunk)[:n]

    def _run(self, x: torch.Tensor, plan: Plan) -> torch.Tensor:
        b, _, h, w = x.shape
        s = self.scale
        if plan.full:
            hp = max(_ceil_to(h, self.align), self.model.minimum)
            wp = max(_ceil_to(w, self.align), self.model.minimum)
            xp = F.pad(x, (0, wp - w, 0, hp - h), mode="replicate") if (hp, wp) != (h, w) else x
            outs = [self._batched(xp[i : i + plan.batch], plan.batch) for i in range(0, b, plan.batch)]
            y = outs[0] if len(outs) == 1 else torch.cat(outs)
            return y[..., : h * s, : w * s]

        th, tw = plan.tile_h, plan.tile_w
        p = _ceil_to(max(0, self.opts.tile_pad), self.align) if self.opts.tile_pad > 0 else 0
        ny, nx = math.ceil(h / th), math.ceil(w / tw)
        xp = F.pad(x, (p, p + nx * tw - w, p, p + ny * th - h), mode="replicate")
        out = torch.empty((b, 3, ny * th * s, nx * tw * s), dtype=x.dtype, device=x.device)
        coords = [(i, iy, ix) for i in range(b) for iy in range(ny) for ix in range(nx)]
        for c in range(0, len(coords), plan.batch):
            group = coords[c : c + plan.batch]
            tiles = torch.stack(
                [xp[i, :, iy * th : iy * th + th + 2 * p, ix * tw : ix * tw + tw + 2 * p] for i, iy, ix in group]
            )
            y = self._batched(tiles, plan.batch)
            for k, (i, iy, ix) in enumerate(group):
                out[i, :, iy * th * s : (iy + 1) * th * s, ix * tw * s : (ix + 1) * tw * s] = y[
                    k, :, p * s : (p + th) * s, p * s : (p + tw) * s
                ]
        return out[..., : h * s, : w * s]


# ---------------------------------------------------------------------- utilidades
def resize(y: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
    """Redimensiona na GPU (bicúbico com antialias ao reduzir)."""
    if y.shape[-2:] == (out_h, out_w):
        return y
    down = out_h < y.shape[-2] or out_w < y.shape[-1]
    return F.interpolate(
        y.float(), size=(out_h, out_w), mode="bicubic", align_corners=False, antialias=down
    ).to(y.dtype)

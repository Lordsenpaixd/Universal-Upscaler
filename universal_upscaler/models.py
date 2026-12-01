"""Catálogo de modelos gratuitos (licença BSD-3, Real-ESRGAN), download e carregamento.

Todos os pesos são baixados dos releases oficiais do projeto Real-ESRGAN no GitHub
e verificados por SHA-256 antes do uso. Modelos personalizados (.pth/.safetensors)
de qualquer arquitetura suportada pelo `spandrel` também podem ser carregados.
"""

from __future__ import annotations

import hashlib
import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import paths

log = logging.getLogger(__name__)

_RELEASES = "https://github.com/xinntao/Real-ESRGAN/releases/download"


@dataclass(frozen=True)
class ModelFile:
    filename: str
    url: str
    sha256: str


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    category: str  # "anime" | "film"
    scale: int
    description: str
    file: ModelFile
    #: Modelo "fraco" usado para interpolação de pesos (controle de denoise).
    denoise_partner: ModelFile | None = None
    license: str = "BSD-3-Clause (Real-ESRGAN)"


_GENERAL_WDN = ModelFile(
    "realesr-general-wdn-x4v3.pth",
    f"{_RELEASES}/v0.2.5.0/realesr-general-wdn-x4v3.pth",
    "1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca",
)

MODELS: dict[str, ModelSpec] = {
    m.id: m
    for m in [
        ModelSpec(
            id="anime-video",
            name="Anime • Vídeo rápido (realesr-animevideov3)",
            category="anime",
            scale=4,
            description="Compacto e muito rápido; feito para episódios de anime. Recomendado.",
            file=ModelFile(
                "realesr-animevideov3.pth",
                f"{_RELEASES}/v0.2.5.0/realesr-animevideov3.pth",
                "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d",
            ),
        ),
        ModelSpec(
            id="anime-hq",
            name="Anime • Alta qualidade (RealESRGAN_x4plus_anime_6B)",
            category="anime",
            scale=4,
            description="Traços mais nítidos e limpos; ~6x mais lento que o modelo de vídeo.",
            file=ModelFile(
                "RealESRGAN_x4plus_anime_6B.pth",
                f"{_RELEASES}/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
                "f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da",
            ),
        ),
        ModelSpec(
            id="film-fast",
            name="Filme • Rápido c/ denoise ajustável (realesr-general-x4v3)",
            category="film",
            scale=4,
            description="Compacto, para live-action; o controle de denoise preserva grão/textura.",
            file=ModelFile(
                "realesr-general-x4v3.pth",
                f"{_RELEASES}/v0.2.5.0/realesr-general-x4v3.pth",
                "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
            ),
            denoise_partner=_GENERAL_WDN,
        ),
        ModelSpec(
            id="film-hq",
            name="Filme • Alta qualidade (RealESRGAN_x4plus)",
            category="film",
            scale=4,
            description="RRDB completo (23 blocos). Mais detalhe, porém lento em vídeo.",
            file=ModelFile(
                "RealESRGAN_x4plus.pth",
                f"{_RELEASES}/v0.1.0/RealESRGAN_x4plus.pth",
                "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
            ),
        ),
        ModelSpec(
            id="film-natural",
            name="Filme • Natural, sem artefatos GAN (RealESRNet_x4plus)",
            category="film",
            scale=4,
            description="Resultado mais suave e fiel; evita texturas 'inventadas' em rostos.",
            file=ModelFile(
                "RealESRNet_x4plus.pth",
                f"{_RELEASES}/v0.1.1/RealESRNet_x4plus.pth",
                "a820b9bde89a874d7599d545567308ce6c128fc8754a53208eda016d40aa81df",
            ),
        ),
        ModelSpec(
            id="film-2x",
            name="Filme • 2x (RealESRGAN_x2plus)",
            category="film",
            scale=2,
            description="Fator nativo 2x (ex.: 1080p -> 4K) com menos processamento que 4x.",
            file=ModelFile(
                "RealESRGAN_x2plus.pth",
                f"{_RELEASES}/v0.2.1/RealESRGAN_x2plus.pth",
                "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
            ),
        ),
    ]
}

DEFAULT_MODEL = "anime-video"

ProgressFn = Callable[[int, int], None]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_file(mf: ModelFile, progress: ProgressFn | None = None) -> Path:
    """Baixa (se necessário) e verifica o arquivo do modelo. Retorna o caminho local."""
    dest = paths.models_dir() / mf.filename
    if dest.is_file():
        if sha256_of(dest) == mf.sha256:
            return dest
        log.warning("Hash inválido para %s; baixando novamente.", dest.name)
        dest.unlink()

    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("Baixando %s ...", mf.url)
    req = urllib.request.Request(mf.url, headers={"User-Agent": "UniversalUpscaler"})
    h = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            h.update(chunk)
            done += len(chunk)
            if progress:
                progress(done, total)
    if h.hexdigest() != mf.sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Falha na verificação SHA-256 de {mf.filename}; download corrompido.")
    os.replace(tmp, dest)
    return dest


def download_all(progress: Callable[[str, int, int], None] | None = None) -> None:
    files = {m.file.filename: m.file for m in MODELS.values()}
    files.update({m.denoise_partner.filename: m.denoise_partner for m in MODELS.values() if m.denoise_partner})
    for mf in files.values():
        ensure_file(mf, (lambda d, t, n=mf.filename: progress(n, d, t)) if progress else None)


@dataclass
class LoadedModel:
    module: "object"  # torch.nn.Module
    scale: int
    arch: str  # id de arquitetura do spandrel ("Compact", "ESRGAN", ...)
    label: str
    supports_half: bool
    multiple_of: int
    minimum: int
    #: Identificador estável dos pesos (usado no cache de engines TensorRT)
    fingerprint: str


def _load_state_dict(path: Path) -> dict:
    import torch  # noqa: PLC0415

    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file  # noqa: PLC0415

        sd = load_file(str(path))
    else:
        sd = torch.load(str(path), map_location="cpu", weights_only=True)
    for key in ("params_ema", "params", "state_dict", "model"):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    return sd


def interpolate_weights(a: dict, b: dict, alpha: float) -> dict:
    """Deep Network Interpolation: alpha*a + (1-alpha)*b."""
    if a.keys() != b.keys():
        raise ValueError("Modelos incompatíveis para interpolação de pesos.")
    out = {}
    for k, va in a.items():
        vb = b[k]
        if va.is_floating_point():
            out[k] = va * alpha + vb * (1.0 - alpha)
        else:
            out[k] = va
    return out


def load(model: str, denoise: float | None = None, progress: ProgressFn | None = None) -> LoadedModel:
    """Carrega um modelo do catálogo (por id) ou um arquivo .pth/.safetensors."""
    from spandrel import ImageModelDescriptor, ModelLoader  # noqa: PLC0415

    spec = MODELS.get(model)
    if spec is not None:
        path = ensure_file(spec.file, progress)
        sd = _load_state_dict(path)
        fp = spec.file.sha256[:16]
        label = spec.name
        if spec.denoise_partner is not None and denoise is not None and denoise < 1.0:
            denoise = min(max(float(denoise), 0.0), 1.0)
            partner = _load_state_dict(ensure_file(spec.denoise_partner, progress))
            sd = interpolate_weights(sd, partner, denoise)
            fp += f"-dn{int(round(denoise * 100)):03d}"
            label += f" [denoise {denoise:.2f}]"
    else:
        path = Path(model)
        if not path.is_file():
            raise FileNotFoundError(
                f"Modelo '{model}' não encontrado. Use um id do catálogo "
                f"({', '.join(MODELS)}) ou o caminho de um arquivo .pth/.safetensors."
            )
        sd = _load_state_dict(path)
        fp = sha256_of(path)[:16]
        label = path.name

    desc = ModelLoader().load_from_state_dict(sd)
    if not isinstance(desc, ImageModelDescriptor):
        raise TypeError("O arquivo não é um modelo de imagem suportado.")
    if desc.input_channels != 3 or desc.output_channels != 3:
        raise TypeError("Apenas modelos RGB (3 canais) são suportados.")
    req = desc.size_requirements
    return LoadedModel(
        module=desc.model.eval(),
        scale=int(desc.scale),
        arch=desc.architecture.id,
        label=label,
        supports_half=bool(desc.supports_half),
        multiple_of=max(1, int(req.multiple_of)),
        minimum=max(1, int(req.minimum)),
        fingerprint=fp,
    )

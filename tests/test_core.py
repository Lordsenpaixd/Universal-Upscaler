import os
import sys

import pytest
import torch
import torch.nn as nn

from universal_upscaler import engine, models, platform_check
from universal_upscaler.engine import EngineOptions, Plan, Upscaler
from universal_upscaler.models import LoadedModel


def make_model(net: nn.Module, scale: int, arch: str = "Test", multiple_of: int = 1) -> LoadedModel:
    return LoadedModel(net, scale, arch, "test", True, multiple_of, 1, "test")


class Pointwise(nn.Module):
    """1x1 conv + upsample nearest: sem dependência espacial -> tiling deve ser exato."""

    def __init__(self, scale=4):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 1)
        self.up = nn.Upsample(scale_factor=scale, mode="nearest")

    def forward(self, x):
        return self.up(self.conv(x))


class Conv3(nn.Module):
    def __init__(self, scale=2):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 3 * scale * scale, 3, padding=1))
        self.ps = nn.PixelShuffle(scale)

    def forward(self, x):
        return self.ps(self.body(x))


def cpu_opts(**kw):
    return EngineOptions(device="cpu", half=False, backend="pytorch", **kw)


# ------------------------------------------------------------------ plataforma
@pytest.mark.parametrize(
    "text,expected",
    [("26H2", (26, 2)), ("25h2", (25, 2)), (" 24H2 ", (24, 2)), ("21H2", (21, 2)), ("", None), ("2004", None), ("26H3", None)],
)
def test_parse_display_version(text, expected):
    assert platform_check.parse_display_version(text) == expected


def test_version_ordering():
    assert platform_check.parse_display_version("26H2") >= platform_check.MIN_DISPLAY_VERSION
    assert platform_check.parse_display_version("27H1") >= platform_check.MIN_DISPLAY_VERSION
    assert platform_check.parse_display_version("26H1") < platform_check.MIN_DISPLAY_VERSION
    assert platform_check.parse_display_version("25H2") < platform_check.MIN_DISPLAY_VERSION


@pytest.mark.skipif(sys.platform == "win32", reason="verifica a recusa fora do Windows")
def test_non_windows_is_rejected(monkeypatch):
    monkeypatch.delenv("UU_ALLOW_UNSUPPORTED", raising=False)
    with pytest.raises(platform_check.PlatformError):
        platform_check.check_windows()
    monkeypatch.setenv("UU_ALLOW_UNSUPPORTED", "1")
    assert platform_check.check_windows() is None


# ------------------------------------------------------------------ tiling
@pytest.mark.parametrize("h,w", [(37, 53), (64, 64), (100, 31)])
@pytest.mark.parametrize("tile,batch", [(16, 1), (24, 3), (32, 2)])
def test_tiling_is_exact_for_pointwise(h, w, tile, batch):
    torch.manual_seed(0)
    up_full = Upscaler(make_model(Pointwise(4), 4), cpu_opts(tile=0))
    up_tile = Upscaler(make_model(Pointwise(4), 4), cpu_opts(tile=tile, tile_batch=batch, tile_pad=8))
    up_tile.net.load_state_dict(up_full.net.state_dict())
    x = torch.rand(2, 3, h, w)
    a, b = up_full(x), up_tile(x)
    assert a.shape == b.shape == (2, 3, h * 4, w * 4)
    torch.testing.assert_close(a, b)


def test_tiling_matches_interior_for_conv():
    torch.manual_seed(0)
    net = Conv3(2)
    up_full = Upscaler(make_model(net, 2), cpu_opts(tile=0))
    up_tile = Upscaler(make_model(net, 2), cpu_opts(tile=24, tile_pad=8, tile_batch=4))
    x = torch.rand(1, 3, 70, 90)
    a, b = up_full(x), up_tile(x)
    assert a.shape == b.shape == (1, 3, 140, 180)
    m = 2 * 2  # campo receptivo (2 convs 3x3) na saída 2x
    torch.testing.assert_close(a[..., m:-m, m:-m], b[..., m:-m, m:-m])


def test_alignment_respects_multiple_of():
    up = Upscaler(make_model(Pointwise(2), 2, multiple_of=4), cpu_opts(tile=10, tile_batch=1))
    plan = up.initial_plan(50, 50)
    assert plan.tile_h % 4 == 0 and plan.tile_w % 4 == 0
    assert up(torch.rand(1, 3, 50, 50)).shape == (1, 3, 100, 100)


def test_auto_plan_uses_profiles():
    up = Upscaler(make_model(Pointwise(4), 4, arch="Compact"), cpu_opts())
    assert up.initial_plan(1080, 1920).full
    up = Upscaler(make_model(Pointwise(4), 4, arch="ESRGAN"), cpu_opts())
    plan = up.initial_plan(1080, 1920)
    # blocos que dividem 1080x1920 por igual (3x4 de 360x480), sem sobra
    assert not plan.full and (plan.tile_h, plan.tile_w) == (360, 480)


def test_oom_shrinks_plan_and_remembers(monkeypatch):
    up = Upscaler(make_model(Pointwise(4), 4), cpu_opts(tile=0, tile_batch=2))
    calls = []
    real = up._run

    def fake_run(x, plan):
        calls.append(plan)
        if plan.full or plan.batch > 1:
            raise torch.cuda.OutOfMemoryError("simulado")
        return real(x, plan)

    monkeypatch.setattr(up, "_run", fake_run)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    y = up(torch.rand(1, 3, 300, 400))
    assert y.shape == (1, 3, 1200, 1600)
    assert calls[0].full and calls[-1].batch == 1 and not calls[-1].full
    n = len(calls)
    up(torch.rand(1, 3, 300, 400))
    assert len(calls) == n + 1  # plano memorizado: sem novas tentativas


def test_shrink_eventually_gives_up():
    up = Upscaler(make_model(Pointwise(4), 4), cpu_opts())
    with pytest.raises(torch.cuda.OutOfMemoryError):
        up._shrink(Plan(64, 64, 1), 1000, 1000)


# ------------------------------------------------------------------ conversões
def test_resize_even():
    y = torch.rand(1, 3, 40, 60)
    assert engine.resize(y, 20, 30).shape == (1, 3, 20, 30)
    assert engine.resize(y, 40, 60) is y


# ------------------------------------------------------------------ modelos
def test_interpolate_weights():
    a = {"w": torch.ones(2), "n": torch.tensor([3])}
    b = {"w": torch.zeros(2), "n": torch.tensor([3])}
    out = models.interpolate_weights(a, b, 0.25)
    torch.testing.assert_close(out["w"], torch.full((2,), 0.25))
    assert torch.equal(out["n"], a["n"])


def test_catalog_is_consistent():
    for m in models.MODELS.values():
        assert len(m.file.sha256) == 64 and m.file.url.startswith("https://github.com/xinntao/Real-ESRGAN/")
    assert models.DEFAULT_MODEL in models.MODELS


@pytest.mark.skipif(not os.environ.get("UU_TEST_MODELS"), reason="defina UU_TEST_MODELS com os .pth baixados")
@pytest.mark.parametrize("mid", list(models.MODELS))
def test_real_models_load_and_tile(mid):
    lm = models.load(mid, denoise=0.3)
    assert lm.scale == models.MODELS[mid].scale
    up_full = Upscaler(lm, cpu_opts(tile=0))
    up_tile = Upscaler(lm, cpu_opts(tile=64, tile_pad=32, tile_batch=4))
    # conteúdo suave (parecido com imagens reais); ruído puro faz o GAN "alucinar"
    g = torch.Generator().manual_seed(0)
    x = torch.nn.functional.interpolate(torch.rand(1, 3, 8, 10, generator=g), size=(96, 128), mode="bicubic")
    x = x.clamp(0, 1)
    a, b = up_full(x), up_tile(x)
    s = lm.scale
    assert a.shape == b.shape == (1, 3, 96 * s, 128 * s)
    assert torch.isfinite(b).all()
    # RRDB/Compact têm campo receptivo maior que o contexto do bloco: em imagem tão pequena
    # (muitas junções) sobra uma diferença pequena e localizada.
    assert float((a - b).abs().mean()) < 0.06


# ------------------------------------------------------------------ TensorRT (simulado)
def test_trt_dynamic_engine_reused_across_resolutions(monkeypatch):
    from universal_upscaler import trt_backend

    built = []

    class FakeRunner:
        def __init__(self, net, dtype, rng, key, say, cancel, opt_level=3):
            built.append(rng)
            self.net, self.range = net, rng

        def accepts(self, shape):
            return self.range.contains(shape)

        def __call__(self, x):
            assert self.accepts(tuple(x.shape))
            return self.net(x)

    monkeypatch.setattr(trt_backend, "TrtRunner", FakeRunner)
    up = Upscaler(make_model(Pointwise(4), 4, arch="Compact"), cpu_opts(trt_dynamic=True))
    up.backend = "tensorrt"
    for h, w in [(1080, 1920), (720, 1280), (480, 854), (1080, 1440)]:
        assert up(torch.rand(1, 3, h, w)).shape == (1, 3, h * 4, w * 4)
    assert len(built) == 1 and built[0].dynamic  # uma única engine para todas as resoluções
    assert built[0].opt == (1, 3, 1080, 1920)
    # faixa justa na orientação paisagem (não 1984x1984): menos VRAM reservada
    assert built[0].max[3] >= 1920 and built[0].max[2] <= 1152
    # 4K excede o quadro inteiro -> blocos, que ainda cabem na mesma engine
    up(torch.rand(1, 3, 2160, 3840))
    assert len(built) == 1
    # forma gigante fora da faixa -> engine fixa só para ela
    up.opts.tile = 0
    up._plans.clear()
    up(torch.rand(1, 3, 64, 4096))
    assert len(built) == 2 and not built[1].dynamic


def test_shape_range():
    from universal_upscaler.trt_backend import ShapeRange

    r = ShapeRange((1, 3, 8, 8), (2, 3, 392, 512), (2, 3, 768, 768))
    assert r.contains((2, 3, 392, 512)) and r.contains((1, 3, 8, 768))
    assert not r.contains((3, 3, 64, 64)) and not r.contains((1, 3, 800, 64))
    assert r.tag() == "dyn_b2_s768x768"
    assert ShapeRange.fixed((1, 3, 64, 64)).tag() == "1x3x64x64"


def test_trt_compact_defaults_to_static_engines(monkeypatch):
    from universal_upscaler import trt_backend

    built = []

    class FakeRunner:
        def __init__(self, net, dtype, rng, key, say, cancel, opt_level=3):
            built.append((rng, opt_level))
            self.net, self.range = net, rng

        def accepts(self, shape):
            return self.range.contains(shape)

        def __call__(self, x):
            return self.net(x)

    monkeypatch.setattr(trt_backend, "TrtRunner", FakeRunner)
    up = Upscaler(make_model(Pointwise(4), 4, arch="Compact"), cpu_opts())
    up.backend = "tensorrt"
    up(torch.rand(1, 3, 1080, 1920))
    up(torch.rand(1, 3, 1080, 1920))
    up(torch.rand(1, 3, 720, 1280))
    assert [r.dynamic for r, _ in built] == [False, False]  # uma engine exata por resolução
    assert all(level == 5 for _, level in built)
    heavy = Upscaler(make_model(Pointwise(4), 4, arch="ESRGAN"), cpu_opts())
    assert heavy.trt_dynamic and heavy.trt_opt_level == 3

"""Backend TensorRT (opcional) — maior desempenho na RTX 4060.

Fluxo: modelo PyTorch FP16 -> ONNX FP16 -> engine TensorRT "strongly typed" com
forma fixa (o pipeline sempre envia blocos de mesmo tamanho). As engines ficam em
cache em %LOCALAPPDATA%\\UniversalUpscaler\\tensorrt e são reaproveitadas.

Compatível com TensorRT 10.x e 11.x (o 11 removeu a tipagem fraca / BuilderFlag.FP16,
por isso a precisão vem do próprio ONNX exportado em FP16).
"""

from __future__ import annotations

import logging
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

from dataclasses import dataclass

import torch

from . import paths
from .errors import Cancelled

log = logging.getLogger(__name__)

LogFn = Callable[[str], None]


def is_available() -> bool:
    try:
        import tensorrt  # noqa: F401, PLC0415

        return True
    except Exception:  # noqa: BLE001 - DLLs ausentes, versão errada etc.
        return False


def _trt():
    import tensorrt as trt  # noqa: PLC0415

    return trt


def _gpu_tag() -> str:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    name = re.sub(r"[^A-Za-z0-9]+", "", props.name)
    return f"{name}-sm{props.major}{props.minor}"


Shape = tuple[int, int, int, int]


@dataclass(frozen=True)
class ShapeRange:
    """Faixa de formas aceitas pela engine (min/opt/max do perfil de otimização)."""

    min: Shape
    opt: Shape
    max: Shape

    @staticmethod
    def fixed(shape: Shape) -> "ShapeRange":
        return ShapeRange(shape, shape, shape)

    @property
    def dynamic(self) -> bool:
        return self.min != self.max

    def contains(self, shape: tuple[int, ...]) -> bool:
        return len(shape) == 4 and all(lo <= v <= hi for lo, v, hi in zip(self.min, shape, self.max))

    def tag(self) -> str:
        if self.dynamic:
            # Independe da resolução: uma engine por modelo serve para todos os vídeos.
            return "dyn_b{}_s{}x{}".format(self.max[0], self.max[2], self.max[3])
        return "x".join(map(str, self.max))


def engine_path(cache_key: str, rng: ShapeRange) -> Path:
    trt = _trt()
    return paths.trt_cache_dir() / f"{cache_key}_{rng.tag()}_trt{trt.__version__}_{_gpu_tag()}.engine"


def _export_onnx(net: torch.nn.Module, sample: torch.Tensor, dest: Path, dynamic: bool) -> None:
    kwargs = dict(input_names=["input"], output_names=["output"])
    # Exportador por tracing primeiro: lida bem com eixos dinâmicos nos modelos do
    # spandrel (validado contra o PyTorch em Compact e RRDB 2x/4x).
    axes = {"input": {0: "b", 2: "h", 3: "w"}, "output": {0: "b", 2: "oh", 3: "ow"}} if dynamic else None
    try:
        torch.onnx.export(net, (sample,), str(dest), dynamo=False, opset_version=17, dynamic_axes=axes, **kwargs)
        return
    except Exception as exc:  # noqa: BLE001
        if dynamic:
            raise
        log.info("Exportação ONNX (TorchScript) falhou (%s); usando dynamo.", exc)
    torch.onnx.export(net, (sample,), str(dest), dynamo=True, external_data=False, **kwargs)


def _make_progress_monitor(trt, say: LogFn, cancel: threading.Event | None, t0: float):
    """IProgressMonitor (TensorRT 10+): mostra o andamento e permite cancelar."""
    base = getattr(trt, "IProgressMonitor", None)
    if base is None:
        return None

    class Monitor(base):  # type: ignore[misc, valid-type]
        def __init__(self) -> None:
            base.__init__(self)
            self.last = 0.0
            self.top: dict[str, int] = {}

        def phase_start(self, phase_name, parent_phase, num_steps):
            if parent_phase is None:
                self.top[phase_name] = max(1, num_steps)
                say(f"  TensorRT: {phase_name} ({time.perf_counter() - t0:.0f}s)")

        def step_complete(self, phase_name, step):
            now = time.perf_counter()
            if phase_name in self.top and now - self.last > 10:
                self.last = now
                pct = 100 * (step + 1) // self.top[phase_name]
                say(f"  TensorRT: {phase_name} {pct}% ({now - t0:.0f}s)")
            return not (cancel is not None and cancel.is_set())

        def phase_finish(self, phase_name):
            pass

    return Monitor()


def build_engine(
    net: torch.nn.Module,
    rng: ShapeRange,
    dtype: torch.dtype,
    dest: Path,
    log_fn: LogFn | None = None,
    cancel: threading.Event | None = None,
    opt_level: int = 3,
) -> None:
    trt = _trt()
    say = log_fn or log.info
    if rng.dynamic:
        say(
            f"Construindo engine TensorRT deste modelo (até {rng.max[3]}x{rng.max[2]}, lote {rng.max[0]}). "
            "Acontece UMA única vez por modelo e serve para qualquer resolução depois; "
            "modelos de alta qualidade podem levar 5-15 min. O programa NÃO travou."
        )
    else:
        say(
            f"Construindo engine TensorRT para entrada {rng.opt[3]}x{rng.opt[2]} (lote {rng.opt[0]}). "
            "Acontece só uma vez para este tamanho. O programa NÃO travou."
        )
    t0 = time.perf_counter()
    stop_beat = threading.Event()

    def heartbeat() -> None:
        while not stop_beat.wait(30):
            say(f"  ...ainda construindo a engine TensorRT ({time.perf_counter() - t0:.0f}s)")

    beat = threading.Thread(target=heartbeat, name="uu-trt-heartbeat", daemon=True)
    beat.start()
    try:
        _build_engine(trt, net, rng, dtype, dest, say, cancel, t0, opt_level)
    finally:
        stop_beat.set()


def _build_engine(
    trt, net, rng: ShapeRange, dtype, dest: Path, say: LogFn, cancel, t0: float, opt_level: int = 3
) -> None:
    logger = trt.Logger(trt.Logger.WARNING)
    with tempfile.TemporaryDirectory(prefix="uu_onnx_") as tmp:
        onnx_path = Path(tmp) / "model.onnx"
        sample = torch.zeros(rng.opt, dtype=dtype, device="cuda")
        with torch.inference_mode():
            _export_onnx(net, sample, onnx_path, rng.dynamic)
        del sample
        torch.cuda.empty_cache()

        builder = trt.Builder(logger)
        flags = 0
        major = int(trt.__version__.split(".")[0])
        strongly_typed = major >= 11  # TRT 11+: sempre strongly typed
        if not strongly_typed:
            flag = getattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED", None)
            if flag is not None:
                flags |= 1 << int(flag)
                strongly_typed = True
        network = builder.create_network(flags)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(onnx_path)):
            errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"TensorRT não conseguiu ler o ONNX: {errors}")

        config = builder.create_builder_config()
        # 8 GB de VRAM: limitamos o workspace para não disputar memória com o PyTorch.
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
        try:
            config.builder_optimization_level = opt_level
        except AttributeError:
            pass
        if not strongly_typed and dtype == torch.float16:
            # TensorRT antigo sem rede strongly typed: precisão FP16 via flag.
            config.set_flag(trt.BuilderFlag.FP16)

        cache_file = paths.trt_cache_dir() / f"timing_{_gpu_tag()}_trt{trt.__version__}.cache"
        timing = config.create_timing_cache(cache_file.read_bytes() if cache_file.is_file() else b"")
        config.set_timing_cache(timing, True)

        profile = builder.create_optimization_profile()
        profile.set_shape("input", rng.min, rng.opt, rng.max)
        config.add_optimization_profile(profile)
        monitor = _make_progress_monitor(trt, say, cancel, t0)
        if monitor is not None:
            config.progress_monitor = monitor

        if cancel is not None and cancel.is_set():
            raise Cancelled()
        serialized = builder.build_serialized_network(network, config)
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if serialized is None:
            raise RuntimeError("Falha ao construir a engine TensorRT.")
        dest.write_bytes(bytes(serialized))
        try:
            cache_file.write_bytes(bytes(config.get_timing_cache().serialize()))
        except Exception:  # noqa: BLE001 - cache é só otimização
            pass
    say(f"Engine TensorRT pronta em {time.perf_counter() - t0:.0f}s.")


_DTYPES = {}


def _torch_dtype(trt_dtype) -> torch.dtype:
    trt = _trt()
    if not _DTYPES:
        _DTYPES.update({trt.DataType.HALF: torch.float16, trt.DataType.FLOAT: torch.float32})
        bf16 = getattr(trt.DataType, "BF16", None)
        if bf16 is not None:
            _DTYPES[bf16] = torch.bfloat16
    return _DTYPES[trt_dtype]


class TrtRunner:
    """Executa uma engine TensorRT (forma fixa ou faixa dinâmica) com tensores CUDA do PyTorch."""

    def __init__(
        self,
        net: torch.nn.Module,
        dtype: torch.dtype,
        rng: ShapeRange,
        cache_key: str,
        log_fn: LogFn | None = None,
        cancel: threading.Event | None = None,
        opt_level: int = 3,
    ) -> None:
        trt = _trt()
        self.range = rng
        path = engine_path(f"{cache_key}-o{opt_level}", rng)
        if not path.is_file():
            build_engine(net, rng, dtype, path, log_fn, cancel, opt_level)
        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._logger)
        self._engine = self._runtime.deserialize_cuda_engine(path.read_bytes())
        if self._engine is None:
            path.unlink(missing_ok=True)
            raise RuntimeError("Engine TensorRT incompatível/corrompida (removida do cache).")
        self._ctx = self._engine.create_execution_context()
        names = [self._engine.get_tensor_name(i) for i in range(self._engine.num_io_tensors)]
        self._in = next(n for n in names if self._engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self._out = next(n for n in names if self._engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        self._in_dtype = _torch_dtype(self._engine.get_tensor_dtype(self._in))
        self._out_dtype = _torch_dtype(self._engine.get_tensor_dtype(self._out))
        self._shape: tuple[int, ...] | None = None
        self._out_shape: tuple[int, ...] = ()

    def accepts(self, shape: tuple[int, ...]) -> bool:
        return self.range.contains(shape)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        shape = tuple(x.shape)
        if shape != self._shape:
            if not self.accepts(shape):
                raise ValueError(f"Forma {shape} fora da faixa da engine {self.range}")
            self._ctx.set_input_shape(self._in, shape)
            self._out_shape = tuple(self._ctx.get_tensor_shape(self._out))
            self._shape = shape
        x = x.to(self._in_dtype).contiguous()
        out = torch.empty(self._out_shape, dtype=self._out_dtype, device=x.device)
        self._ctx.set_tensor_address(self._in, x.data_ptr())
        self._ctx.set_tensor_address(self._out, out.data_ptr())
        if not self._ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("Execução TensorRT falhou.")
        return out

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


def engine_path(cache_key: str, shape: tuple[int, ...]) -> Path:
    trt = _trt()
    dims = "x".join(map(str, shape))
    return paths.trt_cache_dir() / f"{cache_key}_{dims}_trt{trt.__version__}_{_gpu_tag()}.engine"


def _export_onnx(net: torch.nn.Module, sample: torch.Tensor, dest: Path) -> None:
    kwargs = dict(input_names=["input"], output_names=["output"])
    try:
        torch.onnx.export(net, (sample,), str(dest), dynamo=True, external_data=False, **kwargs)
        return
    except Exception as exc:  # noqa: BLE001
        log.info("Exportação ONNX (dynamo) falhou (%s); usando exportador TorchScript.", exc)
    torch.onnx.export(net, (sample,), str(dest), dynamo=False, opset_version=17, **kwargs)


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
    shape: tuple[int, int, int, int],
    dtype: torch.dtype,
    dest: Path,
    log_fn: LogFn | None = None,
    cancel: threading.Event | None = None,
) -> None:
    trt = _trt()
    say = log_fn or log.info
    say(
        f"Construindo engine TensorRT para entrada {shape[2]}x{shape[3]} (lote {shape[0]}). "
        "Acontece só uma vez por modelo/resolução; modelos de alta qualidade podem levar 5-15 min. "
        "O programa NÃO travou — o andamento aparece abaixo."
    )
    t0 = time.perf_counter()
    stop_beat = threading.Event()

    def heartbeat() -> None:
        while not stop_beat.wait(30):
            say(f"  ...ainda construindo a engine TensorRT ({time.perf_counter() - t0:.0f}s)")

    beat = threading.Thread(target=heartbeat, name="uu-trt-heartbeat", daemon=True)
    beat.start()
    try:
        _build_engine(trt, net, shape, dtype, dest, say, cancel, t0)
    finally:
        stop_beat.set()


def _build_engine(trt, net, shape, dtype, dest: Path, say: LogFn, cancel, t0: float) -> None:
    logger = trt.Logger(trt.Logger.WARNING)
    with tempfile.TemporaryDirectory(prefix="uu_onnx_") as tmp:
        onnx_path = Path(tmp) / "model.onnx"
        sample = torch.zeros(shape, dtype=dtype, device="cuda")
        with torch.inference_mode():
            _export_onnx(net, sample, onnx_path)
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
        if not strongly_typed and dtype == torch.float16:
            # TensorRT antigo sem rede strongly typed: precisão FP16 via flag.
            config.set_flag(trt.BuilderFlag.FP16)

        cache_file = paths.trt_cache_dir() / f"timing_{_gpu_tag()}_trt{trt.__version__}.cache"
        timing = config.create_timing_cache(cache_file.read_bytes() if cache_file.is_file() else b"")
        config.set_timing_cache(timing, True)

        profile = builder.create_optimization_profile()
        profile.set_shape("input", shape, shape, shape)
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
    """Executa uma engine TensorRT de forma fixa usando tensores CUDA do PyTorch."""

    def __init__(
        self,
        net: torch.nn.Module,
        dtype: torch.dtype,
        shape: tuple[int, int, int, int],
        cache_key: str,
        log_fn: LogFn | None = None,
        cancel: threading.Event | None = None,
    ) -> None:
        trt = _trt()
        path = engine_path(cache_key, shape)
        if not path.is_file():
            build_engine(net, shape, dtype, path, log_fn, cancel)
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
        self.shape = tuple(shape)
        self._ctx.set_input_shape(self._in, self.shape)
        self._in_dtype = _torch_dtype(self._engine.get_tensor_dtype(self._in))
        self._out_dtype = _torch_dtype(self._engine.get_tensor_dtype(self._out))
        self._out_shape = tuple(self._ctx.get_tensor_shape(self._out))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if tuple(x.shape) != self.shape:
            raise ValueError(f"Forma {tuple(x.shape)} difere da engine {self.shape}")
        x = x.to(self._in_dtype).contiguous()
        out = torch.empty(self._out_shape, dtype=self._out_dtype, device=x.device)
        self._ctx.set_tensor_address(self._in, x.data_ptr())
        self._ctx.set_tensor_address(self._out, out.data_ptr())
        if not self._ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("Execução TensorRT falhou.")
        return out

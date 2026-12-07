"""Экспорт в ONNX и статическое квантование INT8 средствами ONNX Runtime."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from .config import N_SENSORS, WINDOW

INPUT_NAME = "window"


def export_onnx(model: torch.nn.Module, path: Path, output_name: str = "logits") -> None:
    """Экспорт с динамической осью пакета. BatchNorm сливается со свёрткой при экспорте."""
    model.eval()
    dummy = torch.zeros(1, N_SENSORS, WINDOW)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, (dummy,), str(path),
        input_names=[INPUT_NAME], output_names=[output_name],
        dynamic_axes={INPUT_NAME: {0: "batch"}, output_name: {0: "batch"}},
        opset_version=17, dynamo=False,
    )


class _Reader(CalibrationDataReader):
    def __init__(self, x: np.ndarray, batch: int = 64):
        self._batches = iter([{INPUT_NAME: x[i:i + batch]} for i in range(0, len(x), batch)])

    def get_next(self):
        return next(self._batches, None)


def quantize_int8(fp32_path: Path, int8_path: Path, calibration: np.ndarray) -> None:
    """Статическое квантование (QDQ): веса INT8 поканально, активации UINT8.

    reduce_range=True защищает от переполнения на x86 без VNNI (AVX2),
    где произведения u8*s8 накапливаются в 16 битах.
    """
    prep = fp32_path.with_suffix(".prep.onnx")
    quant_pre_process(str(fp32_path), str(prep))
    quantize_static(
        str(prep), str(int8_path), _Reader(calibration.astype(np.float32)),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=True,
    )
    prep.unlink(missing_ok=True)


def make_session(path: Path, threads: int = 1, provider: str = "CPUExecutionProvider") -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if provider == "DmlExecutionProvider":
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), so, providers=[provider])


def run(session: ort.InferenceSession, x: np.ndarray, batch: int = 1024) -> np.ndarray:
    outs = [session.run(None, {INPUT_NAME: x[i:i + batch]})[0] for i in range(0, len(x), batch)]
    return np.concatenate(outs)


def file_kb(path: Path) -> float:
    return path.stat().st_size / 1024


def zipped_kb(path: Path) -> float:
    """Размер после сжатия DEFLATE — показывает выигрыш от прунинга (нули сжимаются)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(path, path.name)
    return len(buf.getvalue()) / 1024

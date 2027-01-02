"""ONNX Runtime with its telemetry switched off (ADR-002). Import it only from here."""

import os
from pathlib import Path

# The official Linux builds send usage events to Microsoft by default. The variable keeps the
# uploader from being created; it has to be set before the library is imported.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"

import onnxruntime as ort

# The Windows build ignores the variable: it hands its events to the operating system.
ort.disable_telemetry_events()


def cpu_session(model: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])

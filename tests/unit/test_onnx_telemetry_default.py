"""The process must opt out before a native ORT import can initialize telemetry."""

import json
import os
import subprocess
import sys


def test_app_sets_telemetry_opt_out_before_loading_onnx_runtime():
    environment = dict(os.environ)
    environment.pop("ORT_DISABLE_TELEMETRY", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import app, json, os, sys; "
            "print(json.dumps({'opt_out': os.environ.get('ORT_DISABLE_TELEMETRY'), "
            "'ort_loaded': 'onnxruntime' in sys.modules}))",
        ],
        env=environment,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(result.stdout) == {"opt_out": "1", "ort_loaded": False}

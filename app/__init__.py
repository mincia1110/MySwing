"""MySwing - Baseball Swing Analysis Service."""

import os

# ONNX Runtime 1DS telemetry can initialize during import. Disable its uploader
# before any MySwing submodule imports RTMLib/ORT; a post-import API call is too
# late to prevent initialization events. Launchers should also set this value.
# https://github.com/microsoft/onnxruntime/blob/main/docs/Privacy.md
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

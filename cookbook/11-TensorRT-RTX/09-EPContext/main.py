# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "output"
DEPS = OUTPUT / "deps"
SHAPE = (4, 64)
WEIGHTLESS_OPTIONS = {"nv_weight_stripped_engine_enable_experimental": "1", "nv_use_external_data_initializer": "1"}

if DEPS.is_dir():
    sys.path.insert(0, str(DEPS))


def data():
    rng = np.random.default_rng(2)
    # Binary fractions keep the exact result independent of TF32 rounding.
    x = rng.integers(-16, 17, size=SHAPE).astype(np.float32) / 8
    weight = rng.integers(-16, 17, size=(SHAPE[1], SHAPE[1])).astype(np.float32) / 16
    return x, weight


def make_model(path):
    _, weight = data()
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["samples", "weight"], ["projected"]),
         helper.make_node("Relu", ["projected"], ["result"])],
        "project_relu",
        [helper.make_tensor_value_info("samples", TensorProto.FLOAT, SHAPE)],
        [helper.make_tensor_value_info("result", TensorProto.FLOAT, SHAPE)],
        [numpy_helper.from_array(weight, "weight")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def register_provider():
    import onnxruntime as ort
    import onnxruntime_ep_nv_tensorrt_rtx as plugin

    name = plugin.get_ep_name()
    ort.register_execution_provider_library(name, plugin.get_library_path())
    devices = [device for device in ort.get_ep_devices() if device.ep_name == name]
    if not devices:
        raise RuntimeError(f"{name} reported no supported device")
    return ort, name, devices[:1]


def session_options(ort, devices, weightless=False):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    extra = WEIGHTLESS_OPTIONS if weightless else {}
    options.add_provider_for_devices(devices, {"enable_cuda_graph": "0", **extra})
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    return options


def compile_context(ort, options, source, destination, embedded=True):
    compiler = ort.ModelCompiler(options, str(source), embed_compiled_data_into_model=embedded)
    compiler.compile_to_file(str(destination))
    graph = onnx.load(destination, load_external_data=False).graph
    node, = graph.node
    assert (node.domain, node.op_type) == ("com.microsoft", "EPContext")
    attributes = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
    assert attributes["embed_mode"] == int(embedded)
    content = attributes["ep_cache_context"]
    size = len(content) if embedded else (destination.parent / content.decode()).stat().st_size
    assert size > 0
    print(f"{destination.name}: {size} B {'embedded' if embedded else 'external'} context", flush=True)
    return graph, attributes


def verify(ort, name, devices, path, weightless):
    session = ort.InferenceSession(str(path), sess_options=session_options(ort, devices, weightless))
    assert name in session.get_providers()
    samples, weight = data()
    (result,) = session.run(None, {"samples": samples})
    np.testing.assert_array_equal(result, np.maximum(samples @ weight, 0))
    print(f"Fresh process: {path.name}, output verified using {name}")


def replay(path, weightless=False):
    command = [sys.executable, str(Path(__file__).resolve()), "--reload", str(path)]
    if weightless:
        command.append("--weightless")
    subprocess.run(command, check=True)


def run_contexts(ort, devices):
    artifacts = OUTPUT / "models"
    artifacts.mkdir(parents=True, exist_ok=True)
    options = session_options(ort, devices)
    with TemporaryDirectory(dir=artifacts) as directory:
        root = Path(directory)
        source = root / "source.onnx"
        make_model(source)
        for embedded in (False, True):
            target = root / ("embedded.onnx" if embedded else "external.onnx")
            compile_context(ort, options, source, target, embedded)
            replay(target)
        replay(source)
        for artifact in root.iterdir():
            artifact.replace(artifacts / artifact.name)


def run_weightless(ort, devices):
    with TemporaryDirectory(prefix="rtx-epcontext-") as directory:
        root = Path(directory)
        full, stripped = root / "full.onnx", root / "stripped.onnx"
        with TemporaryDirectory(dir=root) as source_dir:
            source = Path(source_dir) / "source.onnx"
            make_model(source)
            _, baseline = compile_context(ort, session_options(ort, devices), source, full)
            graph, refit = compile_context(ort, session_options(ort, devices, True), source, stripped)
        assert not source.exists() and not baseline.get("ep_refit_table") and refit["ep_refit_table"]
        assert {weight.name for weight in graph.initializer} == {"weight"}
        print("Original ONNX removed. Replaying the stripped context with its retained initializer.", flush=True)
        replay(stripped, weightless=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weightless", action="store_true", help="verify weightless EPContext and refit at load time")
    parser.add_argument("--reload", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if find_spec("onnxruntime_ep_nv_tensorrt_rtx") is None:
        print("Skip: install the optional RTX EP packages as described in README.md")
        return
    ort, name, devices = register_provider()
    if args.reload:
        verify(ort, name, devices, args.reload, args.weightless)
    else:
        print(f"Registered {name} with ORT {ort.__version__}", flush=True)
        if args.weightless:
            run_weightless(ort, devices)
        else:
            run_contexts(ort, devices)


if __name__ == "__main__":
    main()

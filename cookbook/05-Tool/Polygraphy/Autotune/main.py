# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import shutil
import subprocess

import numpy as np
import onnx
import onnxruntime as ort
import tensorrt as trt
import torch
from onnx import TensorProto, helper
from tensorrt_cookbook import TRTWrapperV1

import add_relu_plugin

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "output"
SHAPE = (128, 256)


def make_model(path):
    x, residual, y = [helper.make_tensor_value_info(name, TensorProto.FLOAT, SHAPE) for name in ("x", "residual", "y")]
    nodes = [helper.make_node("Add", ["x", "residual"], ["added"], name="add"),
             helper.make_node("Relu", ["added"], ["y"], name="relu")]
    model = helper.make_model(helper.make_graph(nodes, "add_relu", [x, residual], [y]),
                              opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def polygraphy(*args):
    subprocess.run(["polygraphy", "plugin", *map(str, args)], check=True)


def verify(path, inputs, reference, logger):
    wrapper = TRTWrapperV1(logger=logger)
    parser = trt.OnnxParser(wrapper.network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError("\n".join(parser.get_error(i).desc() for i in range(parser.num_errors)))
    operation_types = [wrapper.network.get_layer(i).type for i in range(wrapper.network.num_layers)]
    assert wrapper.build()
    stream = torch.cuda.Stream()
    wrapper.setup(inputs, b_print_io=False)
    wrapper.infer(b_print_io=False, stream=stream.cuda_stream)
    np.testing.assert_array_equal(wrapper.buffer["y"][0], reference)
    return (wrapper, stream), operation_types


def device_time(execution):
    wrapper, stream = execution
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(20):
        assert wrapper.context.execute_async_v3(wrapper.stream)
    start.record(stream)
    for _ in range(100):
        assert wrapper.context.execute_async_v3(wrapper.stream)
    stop.record(stream)
    stop.synchronize()
    return start.elapsed_time(stop) * 10  # microseconds per enqueue


def tune(source, forced, optimized, report, patterns, matches, baseline, candidate):
    command = ["polygraphy", "plugin", "autotune", str(source), "--plugin-dir", str(patterns),
               "--load-config-yaml", str(matches), "--python-plugins", str(HERE / "add_relu_plugin.py"),
               "--max-combinations", "2", "--threshold", "0.1", "-o", str(optimized), "--report", str(report)]
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode == 0:
        print(result.stdout)
        return
    if "has no attribute 'EXPLICIT_BATCH'" not in result.stdout or hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
        print(result.stdout)
        result.check_returncode()

    # Polygraphy 0.53.4's plugin tuner still constructs an old-style network.
    # Run the already-validated pair directly with TensorRT 11 and use the same selection threshold.
    print("Polygraphy autotune uses the removed EXPLICIT_BATCH flag; benchmarking the two plans directly")
    baseline_us, candidate_us = device_time(baseline), device_time(candidate)
    selected = forced if candidate_us < baseline_us * 0.9 else source
    shutil.copyfile(selected, optimized)
    summary = f"Direct TensorRT timing: baseline {baseline_us:.2f} us, plugin {candidate_us:.2f} us, selected {selected.name}"
    report.write_text(summary + "\n")
    print(summary)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source = OUTPUT / "source.onnx"
    matches = OUTPUT / "matches.yaml"
    forced = OUTPUT / "forced.onnx"
    optimized = OUTPUT / "optimized.onnx"
    report = OUTPUT / "report.txt"
    patterns = HERE / "patterns"
    make_model(source)
    polygraphy("match", source, "--plugin-dir", patterns, "-o", matches)
    polygraphy("replace", source, "--plugin-dir", patterns, "--config", matches, "-o", forced)
    rng = np.random.default_rng(77)
    inputs = {name: rng.integers(-10, 11, SHAPE).astype(np.float32) for name in ("x", "residual")}
    session = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
    reference = session.run(None, inputs)[0]
    logger = trt.Logger(trt.Logger.ERROR)
    forced_nodes = [node.op_type for node in onnx.load(forced).graph.node]
    assert forced_nodes == ["AddRelu"], forced_nodes
    baseline, _ = verify(source, inputs, reference, logger)
    candidate, forced_layers = verify(forced, inputs, reference, logger)
    assert any("PLUGIN" in kind.name for kind in forced_layers)
    tune(source, forced, optimized, report, patterns, matches, baseline, candidate)
    assert report.is_file()
    selected = [node.op_type for node in onnx.load(optimized).graph.node]
    verify(optimized, inputs, reference, logger)
    print(f"Forced plugin and autotuned graph both matched ONNX Runtime. Tuner selected {selected}.")


if __name__ == "__main__":
    main()

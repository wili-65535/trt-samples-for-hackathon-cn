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

"""Transpose blocked INT4 weights while preserving the logical MatMul."""

from pathlib import Path

import numpy as np
import onnx
import onnx_graphsurgeon as gs
import onnxruntime as ort
import tensorrt as trt
from modelopt.onnx.graph_surgery.dq_transpose import transpose_dequantize_linear_weights
from onnx import TensorProto, helper, numpy_helper
from polygraphy.backend.trt import TrtRunner

BATCH = 4
IN_FEATURES = 128
OUT_FEATURES = 96
BLOCK_SIZE = 64


def create_model(rng, path):
    int4 = helper.tensor_dtype_to_np_dtype(TensorProto.INT4)
    weight = rng.integers(-8, 8, size=(IN_FEATURES, OUT_FEATURES), dtype=np.int8).astype(int4)
    scale = rng.integers(1, 33, size=(IN_FEATURES // BLOCK_SIZE, OUT_FEATURES)).astype(np.float16) / 256
    zero_point = np.zeros(scale.shape, dtype=int4)

    graph = helper.make_graph(
        [
            helper.make_node("DequantizeLinear", ["weight", "scale", "zero_point"], ["dense_weight"],
                             name="dequantize_weight", axis=0, block_size=BLOCK_SIZE),
            helper.make_node("MatMul", ["x", "dense_weight"], ["y"], name="matmul"),
        ],
        "blocked_int4_matmul",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [BATCH, IN_FEATURES])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [BATCH, OUT_FEATURES])],
        [numpy_helper.from_array(array, name) for name, array in
         (("weight", weight), ("scale", scale), ("zero_point", zero_point))],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10)
    onnx.checker.check_model(model)
    onnx.save_model(model, path)
    return weight, scale, zero_point


def check_layout(model, original):
    dq, transpose, matmul = model.graph.node
    assert [dq.op_type, transpose.op_type, matmul.op_type] == ["DequantizeLinear", "Transpose", "MatMul"]
    attributes = {attr.name: helper.get_attribute_value(attr) for attr in dq.attribute}
    assert attributes["axis"] == 1 and attributes["block_size"] == BLOCK_SIZE
    assert list(helper.get_attribute_value(transpose.attribute[0])) == [1, 0]
    assert transpose.input[0] == dq.output[0] and transpose.output[0] == matmul.input[1]
    initializers = {tensor.name: numpy_helper.to_array(tensor) for tensor in model.graph.initializer}
    for name, array in zip(dq.input, original):
        stored = initializers[name]
        assert stored.dtype == array.dtype
        np.testing.assert_array_equal(stored, array.T)
    print(f"Weight storage {original[0].shape} -> {initializers[dq.input[0]].shape}, "
          f"scale/zero point {original[1].shape} -> {initializers[dq.input[1]].shape}, DQ axis 0 -> 1")


def run_onnx(path, x):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    return session.run(["y"], {"x": x})[0]


def run_tensorrt(path, x, expected):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        for index in range(parser.num_errors):
            print(parser.get_error(index))
        print(f"{path.stem}: TensorRT parser REJECTED")
        return False

    serialized = builder.build_serialized_network(network, builder.create_builder_config())
    if serialized is None:
        print(f"{path.stem}: TensorRT parser ACCEPTED, builder REJECTED")
        return False
    plan = path.with_suffix(".plan")
    plan.write_bytes(bytes(serialized))
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan.read_bytes())
    assert engine is not None, f"Could not deserialize {plan.name}"
    with TrtRunner(engine) as runner:
        actual = runner.infer({"x": x})["y"]
    np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-3)
    print(f"{path.stem}: TensorRT parser, build and inference PASS, max abs error={np.max(np.abs(actual - expected)):.6g}")
    return True


def main():
    output = Path(__file__).resolve().parent / "output"
    output.mkdir(exist_ok=True)
    original_path = output / "original.onnx"
    transposed_path = output / "transposed.onnx"
    for path in (original_path, transposed_path):
        path.unlink(missing_ok=True)
        path.with_suffix(".plan").unlink(missing_ok=True)

    rng = np.random.default_rng(0)
    arrays = create_model(rng, original_path)
    rewritten = transpose_dequantize_linear_weights(str(original_path), str(transposed_path), use_external_data=False, verbose=False)
    # ModelOpt can append the restoring Transpose after the MatMul consumer.
    ir_version = rewritten.ir_version
    rewritten = gs.export_onnx(gs.import_onnx(rewritten).toposort())
    rewritten.ir_version = ir_version
    onnx.checker.check_model(rewritten)
    onnx.save_model(rewritten, transposed_path)
    check_layout(rewritten, arrays)

    x = rng.uniform(-0.5, 0.5, (BATCH, IN_FEATURES)).astype(np.float16)
    weight, scale, zero_point = [array.astype(np.float32) for array in arrays]
    dense = (weight - zero_point.repeat(BLOCK_SIZE, axis=0)) * scale.repeat(BLOCK_SIZE, axis=0)
    expected = (x.astype(np.float32) @ dense).astype(np.float16)
    original = run_onnx(original_path, x)
    rewritten = run_onnx(transposed_path, x)
    np.testing.assert_array_equal(original, rewritten)
    np.testing.assert_allclose(original, expected, rtol=2e-3, atol=2e-3)
    print("ONNX Runtime CPU: layouts agree element-wise and match NumPy")
    print(f"TensorRT {trt.__version__}")
    results = [run_tensorrt(path, x, original) for path in (original_path, transposed_path)]
    assert all(results), "Both layouts must build and run with TensorRT"


if __name__ == "__main__":
    main()

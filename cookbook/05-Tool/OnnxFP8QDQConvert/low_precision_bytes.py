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

from pathlib import Path

import ml_dtypes
import numpy as np
import onnx
import onnx_graphsurgeon as gs
import onnxruntime as ort
import tensorrt as trt
from tensorrt_cookbook import TRTWrapperV1

OUTPUT = Path(__file__).resolve().parent / "output"


def case(dtype, tensor_type, logger):
    data = np.array([[0.5, -1.25, 2], [-3.5, 0.25, 4]], dtype=dtype)
    x = gs.Variable("x", dtype=np.float32, shape=data.shape)
    weight = gs.Constant("weight", values=data)
    decoded = gs.Variable("decoded", dtype=np.float32, shape=data.shape)
    y = gs.Variable("y", dtype=np.float32, shape=data.shape)
    if tensor_type == onnx.TensorProto.FLOAT8E4M3FN:
        scale = gs.Constant("scale", np.array(1, dtype=np.float32))
        convert = gs.Node(op="DequantizeLinear", inputs=[weight, scale], outputs=[decoded])
    else:
        convert = gs.Node(op="Cast", attrs={"to": onnx.TensorProto.FLOAT}, inputs=[weight], outputs=[decoded])
    nodes = [convert, gs.Node(op="Add", inputs=[x, decoded], outputs=[y])]
    model = gs.export_onnx(gs.Graph(nodes=nodes, inputs=[x], outputs=[y], opset=19, ir_version=10))
    onnx.checker.check_model(model)
    path = OUTPUT / f"{dtype.__name__}.onnx"
    onnx.save(model, path)

    reloaded = onnx.load(path)
    roundtrip = gs.export_onnx(gs.import_onnx(reloaded))
    for graph in (reloaded, roundtrip):
        tensor = next(tensor for tensor in graph.graph.initializer if tensor.name == "weight")
        assert tensor.data_type == tensor_type and list(tensor.dims) == list(data.shape)
        assert tensor.raw_data == data.tobytes()
    print(f"{dtype.__name__}: {data.nbytes} B preserved through ONNX and GraphSurgeon")

    inputs = {"x": np.array([[1, 2, 3], [-1, -2, -3]], dtype=np.float32)}
    model_bytes = roundtrip.SerializeToString()
    reference = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"]).run(None, inputs)[0]
    wrapper = TRTWrapperV1(logger=logger)
    parser = trt.OnnxParser(wrapper.network, logger)
    if not parser.parse(model_bytes):
        raise RuntimeError("\n".join(parser.get_error(i).desc() for i in range(parser.num_errors)))
    assert wrapper.build()
    wrapper.setup(inputs)
    wrapper.infer(b_print_io=False)
    np.testing.assert_array_equal(reference, inputs["x"] + data.astype(np.float32))
    np.testing.assert_array_equal(wrapper.buffer["y"][0], reference)
    print(f"{dtype.__name__}: TensorRT, ONNX Runtime and NumPy agree")


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    logger = trt.Logger(trt.Logger.ERROR)
    case(ml_dtypes.bfloat16, onnx.TensorProto.BFLOAT16, logger)
    case(ml_dtypes.float8_e4m3fn, onnx.TensorProto.FLOAT8E4M3FN, logger)

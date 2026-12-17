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

"""Compare FP32 and explicitly quantized ONNX models in TensorRT.

The QAT model from 00-Data carries its scales in QuantizeLinear and
DequantizeLinear nodes, so both models use the same builder configuration.
"""

import numpy as np
import onnx
from polygraphy.backend.trt import CreateConfig, EngineFromNetwork, NetworkFromOnnxPath, TrtRunner
from polygraphy.logger import G_LOGGER

from tensorrt_cookbook import case_mark, cookbook_path

G_LOGGER.module_severity = G_LOGGER.ERROR

float_onnx = str(cookbook_path("00-Data", "model", "model-trained.onnx"))
qat_onnx = str(cookbook_path("00-Data", "model", "model-trained-int8-qat.onnx"))
data = {"x": np.load(cookbook_path("00-Data", "data", "InferenceData.npy"))}

@case_mark
def case_quantization_lives_in_the_graph_now() -> None:
    """The replacement: Q/DQ nodes carry the scales, TensorRT reads them.

    Nothing is passed to the builder. The difference between the two engines
    below is entirely a property of the two ONNX files.
    """
    for tag, path in [("float model", float_onnx), ("QAT model  ", qat_onnx)]:
        model = onnx.load(path, load_external_data=False)
        n_quantize = sum(1 for node in model.graph.node if node.op_type == "QuantizeLinear")
        n_dequantize = sum(1 for node in model.graph.node if node.op_type == "DequantizeLinear")
        print(f"    {tag}: {len(model.graph.node):3d} nodes, QuantizeLinear {n_quantize}, DequantizeLinear {n_dequantize}")
    print("    the scales are initializers in the QAT file -- no calibration step at build time")
    return

@case_mark
def case_build_and_compare() -> None:
    """Build both, then ask how far apart they are.

    `CompareFunc.simple` with a default tolerance is the wrong tool here: INT8 is
    *supposed* to differ. The question for a quantized model is whether it still
    ranks the classes the same way, which is what `../02-ComparingBackends/`
    reaches for `PostprocessFunc.top_k` plus `CompareFunc.indices` to answer.
    """
    output = {}
    for tag, path in [("float", float_onnx), ("qat", qat_onnx)]:
        with TrtRunner(EngineFromNetwork(NetworkFromOnnxPath(path), config=CreateConfig()), name=tag) as runner:
            output[tag] = {k: np.array(v) for k, v in runner.infer(data).items()}
        print(f"    {tag:<5} engine built, outputs {[f'{k}{tuple(v.shape)}' for k, v in output[tag].items()]}")

    logit_difference = np.abs(output["float"]["y"] - output["qat"]["y"]).max()
    same_argmax = np.array_equal(output["float"]["z"], output["qat"]["z"])
    print(f"    max |float - qat| on logits : {logit_difference:.4f}   <- INT8 is supposed to differ")
    print(f"    same predicted class        : {same_argmax}   <- the question that actually matters")
    return

if __name__ == "__main__":
    case_quantization_lives_in_the_graph_now()
    case_build_and_compare()

    print("\nFinish")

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

import json
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper
import tensorrt as trt
import torch

OUTPUT = Path(__file__).resolve().parent / "output"
SHAPE = (32, 128)


def build_tensor_rt():
    # The cookbook package can import ONNX Runtime, so load the CUDA-matched build first.
    from tensorrt_cookbook import TRTWrapperV1

    tw = TRTWrapperV1(logger=trt.Logger.WARNING)
    x = tw.network.add_input("x", trt.float32, SHAPE)
    one = tw.network.add_constant((1, 1), np.ones((1, 1), dtype=np.float32)).get_output(0)
    y = tw.network.add_elementwise(x, one, trt.ElementWiseOperation.SUM).get_output(0)
    y.name = "y"
    assert tw.build([y])
    return tw


def create_session(ort, stream):
    scale = helper.make_tensor("scale", TensorProto.FLOAT, [], [-2.0])
    node = helper.make_node("Mul", ["x", "scale"], ["y"], name="ort_mul")
    graph = helper.make_graph([node], "pipeline", [helper.make_tensor_value_info("x", TensorProto.FLOAT, SHAPE)],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, SHAPE)], [scale])
    model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
    path = OUTPUT / "mul.onnx"
    onnx.save(model, path)
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(OUTPUT / "ort-profile")
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    return ort.InferenceSession(str(path), sess_options=options, providers=[
        ("CUDAExecutionProvider", {"user_compute_stream": str(stream.cuda_stream)})
    ])


def capture(name, run, stream):
    path = OUTPUT / f"{name}-cupti.json"
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as profile:
        run()
        stream.synchronize()
    profile.export_chrome_trace(str(path))
    events = json.loads(path.read_text())["traceEvents"]
    copies = [event["name"].lower() for event in events if event.get("cat") == "gpu_memcpy"]
    counts = tuple(sum(direction in label for label in copies) for direction in ("htod", "dtoh"))
    print(f"{name}: HtoD={counts[0]}, DtoH={counts[1]}")
    return counts


@torch.inference_mode()
def main():
    OUTPUT.mkdir(exist_ok=True)
    isolated = OUTPUT / "ort-cu13"
    if isolated.is_dir():
        sys.path.insert(0, str(isolated))
    import onnxruntime as ort

    tw = build_tensor_rt()
    runtime = trt.Runtime(tw.logger)
    engine = runtime.deserialize_cuda_engine(tw.engine_bytes)
    assert engine is not None
    first, last = (engine.create_execution_context() for _ in range(2))
    stream = torch.cuda.Stream()
    session = create_session(ort, stream)
    assert session.get_providers()[0] == "CUDAExecutionProvider"
    assert session.get_provider_options()["CUDAExecutionProvider"]["user_compute_stream"] == str(stream.cuda_stream)
    run_options = ort.RunOptions()
    run_options.add_run_config_entry("disable_synchronize_execution_providers", "1")

    with torch.cuda.stream(stream):
        x, intermediate_in, intermediate_out, y = (
            torch.empty(SHAPE, dtype=torch.float32, device="cuda") for _ in range(4)
        )
        cpu_input = torch.empty(SHAPE, dtype=torch.float32, pin_memory=True).fill_(2)
        cpu_output = torch.empty_like(cpu_input, pin_memory=True)
        x.copy_(cpu_input, non_blocking=True)
        for context, src, dst in ((first, x, intermediate_in), (last, intermediate_out, y)):
            assert context.set_tensor_address("x", src.data_ptr())
            assert context.set_tensor_address("y", dst.data_ptr())
        binding = session.io_binding()
        binding.bind_input("x", "cuda", 0, np.float32, SHAPE, intermediate_in.data_ptr())
        binding.bind_output("y", "cuda", 0, np.float32, SHAPE, intermediate_out.data_ptr())

        def device_pipeline():
            assert first.execute_async_v3(stream.cuda_stream)
            session.run_with_iobinding(binding, run_options)
            assert last.execute_async_v3(stream.cuda_stream)

        def transfer_control():
            x.copy_(cpu_input, non_blocking=True)
            device_pipeline()
            cpu_output.copy_(y, non_blocking=True)

        device_pipeline()
        stream.synchronize()
        assert binding.get_outputs()[0].data_ptr() == intermediate_out.data_ptr()
        expected = (cpu_input + 1) * -2 + 1
        assert capture("device-resident", device_pipeline, stream) == (0, 0)
        torch.testing.assert_close(y.cpu(), expected, atol=0, rtol=0)
        assert capture("transfer-control", transfer_control, stream) == (1, 1)
        torch.testing.assert_close(cpu_output, expected, atol=0, rtol=0)

    entries = json.loads(Path(session.end_profiling()).read_text())
    kernels = {event.get("args", {}).get("provider") for event in entries if event.get("cat") == "Node"}
    assert kernels == {"CUDAExecutionProvider"}, kernels
    print(f"ORT {ort.__version__}: CUDA kernel placement, shared addresses, stream ordering and values verified")


if __name__ == "__main__":
    main()

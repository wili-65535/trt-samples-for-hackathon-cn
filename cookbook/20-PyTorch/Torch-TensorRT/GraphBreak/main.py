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

"""Package a mixed TensorRT/PyTorch graph and load it in a fresh process."""

import os
from pathlib import Path
from shutil import rmtree
import subprocess
import sys

import numpy as np
import torch
import torch_tensorrt

DIRECTORY = Path(__file__).resolve().parent
OUTPUT = DIRECTORY / "output"
PACKAGE = OUTPUT / "hybrid.pt2"
BATCHES = (2, 7)


class HybridModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = torch.nn.Linear(32, 32)
        self.last = torch.nn.Linear(32, 16)

    def forward(self, x):
        return self.last(torch.sin(self.first(x).relu())).relu()


@torch.inference_mode()
def load_and_validate():
    # Importing Torch-TensorRT above registers the TensorRT runtime used by the package.
    model = torch._inductor.aoti_load_package(str(PACKAGE), run_single_threaded=True)
    for batch in BATCHES:
        x = np.fromfile(OUTPUT / f"batch-{batch}-x.bin", dtype=np.float32).reshape(batch, 32)
        expected = np.fromfile(OUTPUT / f"batch-{batch}-y.bin", dtype=np.float32).reshape(batch, 16)
        actual = model(torch.from_numpy(x).cuda()).cpu().numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        print(f"Fresh Python process: batch={batch}, package output verified", flush=True)


@torch.inference_mode()
def main():
    if OUTPUT.is_symlink():
        OUTPUT.unlink()
    elif OUTPUT.exists():
        rmtree(OUTPUT)
    OUTPUT.mkdir()
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(OUTPUT / "inductor")
    os.environ["TRITON_CACHE_DIR"] = str(OUTPUT / "triton")
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("highest")
    model = HybridModel().eval().cuda()
    x = torch.randn(4, 32, device="cuda")
    batch = torch.export.Dim("batch", min=2, max=8)
    shapes = ({0: batch},)
    exported = torch.export.export(model, (x,), dynamic_shapes=shapes)
    with torch_tensorrt.dynamo.Debugger(
        logging_dir=str(OUTPUT / "debug"), capture_fx_graph_before=["remove_detach"],
        save_layer_info=True,
    ):
        compiled = torch_tensorrt.dynamo.compile(
            exported, arg_inputs=[torch_tensorrt.Input(min_shape=(2, 32), opt_shape=(4, 32), max_shape=(8, 32))],
            min_block_size=1, torch_executed_ops={torch.ops.aten.sin.default}, disable_tf32=True,
            timing_cache_path=str(OUTPUT / "timing.cache"),
        )
    engines = [name for name, module in compiled.named_children()
               if isinstance(module, torch_tensorrt.dynamo.runtime.TorchTensorRTModule)]
    fallback = [(name, module.graph) for name, module in compiled.named_modules()
                if isinstance(module, torch.fx.GraphModule)
                and any(node.target is torch.ops.aten.sin.default for node in module.graph.nodes)]
    assert len(engines) == 2 and len(fallback) == 1
    assert list((OUTPUT / "debug").rglob("*.svg")) and list((OUTPUT / "debug").rglob("*layer_info*.json"))
    (OUTPUT / "partitions.txt").write_text(str(compiled.graph) + "\n" + str(fallback[0][1]) + "\n")
    print(f"Two TensorRT partitions {engines}; PyTorch sin fallback in {fallback[0][0]}", flush=True)
    torch_tensorrt.save(compiled, str(PACKAGE), output_format="aot_inductor", arg_inputs=[x],
                        dynamic_shapes=shapes, retrace=True)
    for dim in BATCHES:
        sample = torch.randn(dim, 32, device="cuda")
        sample.cpu().numpy().tofile(OUTPUT / f"batch-{dim}-x.bin")
        model(sample).cpu().numpy().tofile(OUTPUT / f"batch-{dim}-y.bin")
    subprocess.run([sys.executable, "-B", "-c", "from main import load_and_validate; load_and_validate()"],
                   cwd=DIRECTORY, check=True)
    run_cpp()


def run_cpp():
    runtime = Path(torch_tensorrt.__file__).parent / "lib" / "libtorchtrt_runtime.so"
    build = OUTPUT / "cpp"
    major, minor = torch.cuda.get_device_capability()
    subprocess.run(
        ["cmake", "-S", str(DIRECTORY), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
         f"-DCMAKE_PREFIX_PATH={torch.utils.cmake_prefix_path}", f"-DTORCH_CUDA_ARCH_LIST={major}.{minor}",
         f"-DTORCHTRT_RUNTIME_LIBRARY={runtime}"],
        check=True,
    )
    subprocess.run(["cmake", "--build", str(build), "--parallel", "2"], check=True)
    subprocess.run([str(build / "hybrid_inference"), str(PACKAGE), *(str(batch) for batch in BATCHES)], check=True)



if __name__ == "__main__":
    main()

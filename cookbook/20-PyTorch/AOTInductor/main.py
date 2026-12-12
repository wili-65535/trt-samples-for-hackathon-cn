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

import math
import subprocess
import sys
from multiprocessing import get_context
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import ATOL, INPUT_SHAPE, NUM_CLASSES, RTOL, make_input, make_model, print_environment, set_fp32_precision, time_block

SOURCE_DIR = Path(__file__).resolve().parent
PACKAGE_NAME = "model.pt2"
BATCHES = (1, 1, 2, 4, 8, 16)

@torch.inference_mode()
def export_model():
    model = make_model()
    x = make_input(8)
    with time_block("Export graph"):
        exported_model = torch.export.export(model, (x,), dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=16)},))
    print(f"Input constraints {exported_model.range_constraints}")

    export_module = exported_model.module()
    for batch in BATCHES:
        x = make_input(batch)
        prob, label = model(x)
        torch.testing.assert_close(export_module(x), (prob, label), rtol=RTOL, atol=ATOL)
        x.cpu().numpy().tofile(SOURCE_DIR / f"batch-{batch}-x.bin")
        prob.cpu().numpy().tofile(SOURCE_DIR / f"batch-{batch}-prob.bin")
        label.cpu().numpy().tofile(SOURCE_DIR / f"batch-{batch}-label.bin")

    package = SOURCE_DIR / PACKAGE_NAME
    with time_block("Compile and package"):
        torch._inductor.aoti_compile_and_package(exported_model, package_path=str(package))
    print(f"AOTI package {package.stat().st_size / 1024:.1f} KiB")


@torch.inference_mode()
def load_in_python():
    set_fp32_precision()
    torch.cuda.synchronize()
    with time_block("Python package load"):
        model = torch._inductor.aoti_load_package(str(SOURCE_DIR / PACKAGE_NAME))
        torch.cuda.synchronize()
    for batch in BATCHES:
        x = torch.from_file(str(SOURCE_DIR / f"batch-{batch}-x.bin"), size=batch * math.prod(INPUT_SHAPE), dtype=torch.float32).reshape(batch, *INPUT_SHAPE).cuda()
        prob = torch.from_file(str(SOURCE_DIR / f"batch-{batch}-prob.bin"), size=batch * NUM_CLASSES, dtype=torch.float32).reshape(batch, NUM_CLASSES)
        label = torch.from_file(str(SOURCE_DIR / f"batch-{batch}-label.bin"), size=batch, dtype=torch.int32).reshape(batch, 1)

        torch.cuda.synchronize()
        with time_block(f"Python batch={batch} inference"):
            output = model(x)
            torch.cuda.synchronize()
        torch.testing.assert_close(tuple(tensor.cpu() for tensor in output), (prob, label), rtol=RTOL, atol=ATOL)


def run_cpp():
    build_dir = SOURCE_DIR / "build"
    major, minor = torch.cuda.get_device_capability()
    command = ["cmake", "-S", str(SOURCE_DIR), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release",
               f"-DCMAKE_PREFIX_PATH={torch.utils.cmake_prefix_path}", f"-DTORCH_CUDA_ARCH_LIST={major}.{minor}"]
    subprocess.run(command, check=True)
    subprocess.run(["cmake", "--build", str(build_dir), "--parallel", "2"], check=True)
    subprocess.run([str(build_dir / "aoti_inference"), str(SOURCE_DIR / PACKAGE_NAME), *(str(batch) for batch in BATCHES)], check=True)


if __name__ == "__main__":
    print_environment()
    set_fp32_precision()

    # Export model
    export_model()

    # Python workflow, run inference in a new process to avoid using initialized CUDA
    python_loader = get_context("spawn").Process(target=load_in_python)
    python_loader.start()
    python_loader.join()
    if python_loader.exitcode != 0:
        raise RuntimeError(f"Python package loader exited with code {python_loader.exitcode}")

    # C++ workflow, run inference in a new process, subprocess or spawn are OK
    run_cpp()

    print("Finish")

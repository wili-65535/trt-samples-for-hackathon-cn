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

import os
from pathlib import Path
import shutil
import subprocess


HERE = Path(__file__).resolve().parent
SAMPLE = HERE.parents[1] / "04-Plugin" / "BasicExample"


def main():
    output = HERE / "output"
    output.mkdir(exist_ok=True)
    nvcc = os.environ.get("NVCC") or shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    subprocess.run([
        nvcc, "-std=c++17", "-arch=native", "-I", str(SAMPLE), "-I", str(HERE.parents[1] / "include"),
        str(HERE / "main.cu"), str(SAMPLE / "AddScalarPlugin.cu"), "-lnvinfer", "-o", str(output / "run")
    ], check=True, cwd=HERE)
    subprocess.run([str(output / "run")], check=True, cwd=HERE)


if __name__ == "__main__":
    main()

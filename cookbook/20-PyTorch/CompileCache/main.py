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
import subprocess
import sys
from pathlib import Path

import torch
from torch._dynamo.utils import counters

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import make_input, make_model, print_environment, set_fp32_precision, time_block, compiler_cache_environment, reset_output_directory

SOURCE_DIR = Path(__file__).resolve().parent

@torch.inference_mode()
def run_in_process(stage, artifact_file):
    print_environment()
    set_fp32_precision()
    model = make_model()
    x = make_input()
    expected_prob, expected_top1 = model(x)
    torch.cuda.synchronize()

    if stage == "restored":
        with time_block("Restore compiler cache"):
            cache_info = torch.compiler.load_cache_artifacts(artifact_file.read_bytes())
        if cache_info is None:
            raise RuntimeError("Restoring compiler cache artifacts failed")

    with time_block(f"{stage} compile and first call"):
        compiled = torch.compile(model, fullgraph=True, dynamic=False)
        actual_prob, actual_top1 = compiled(x)
        torch.cuda.synchronize()
    torch.testing.assert_close([actual_prob, actual_top1], [expected_prob, expected_top1], rtol=1e-2, atol=1e-3)
    inductor_hits = counters["inductor"]["fxgraph_cache_hit"]
    autograd_hits = counters["aot_autograd"]["autograd_cache_hit"]
    print(f"{stage}, Inductor graph cache hits={inductor_hits}, AOTAutograd cache hits={autograd_hits}, Top-1 parity=PASS")

    if stage == "cold":
        artifacts = torch.compiler.save_cache_artifacts()
        if artifacts is None:
            raise RuntimeError("The compiler produced no cache artifacts")
        artifact_bytes, _ = artifacts
        artifact_file.write_bytes(artifact_bytes)
        print(f"Serialized compiler cache: {len(artifact_bytes)} bytes")
    else:
        assert inductor_hits + autograd_hits > 0, "Expected to reuse the restored cache"

def main():
    output_dir = reset_output_directory(SOURCE_DIR / "output")
    artifact_file = output_dir / "compiler-cache.bin"
    for stage in ("cold", "restored"):
        cache = output_dir / stage
        env = dict(os.environ, **compiler_cache_environment(cache))
        subprocess.run([sys.executable, "-u", "-c", "import sys; from pathlib import Path; from main import run_in_process; "
                        "run_in_process(sys.argv[1], Path(sys.argv[2]))", stage, str(artifact_file)], cwd=SOURCE_DIR, env=env, check=True)
    print("Finish")

if __name__ == "__main__":
    main()

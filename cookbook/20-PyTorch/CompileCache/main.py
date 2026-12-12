# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from torch._dynamo.utils import counters

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import GatedResidualClassifier, print_environment, set_fp32_precision, time_block

SOURCE_DIR = Path(__file__).resolve().parent
WIDTH = 4096


@torch.inference_mode()
def run_in_process(stage, artifact_file):
    print_environment()
    set_fp32_precision()
    torch.manual_seed(0)
    model = GatedResidualClassifier(width=WIDTH).eval().cuda()
    x = torch.randn(16, WIDTH, device="cuda")
    expected = model(x)
    torch.cuda.synchronize()

    if stage == "restored":
        with time_block("Restore compiler cache"):
            cache_info = torch.compiler.load_cache_artifacts(artifact_file.read_bytes())
        if cache_info is None:
            raise RuntimeError("Restoring compiler cache artifacts failed")

    with time_block(f"{stage} compile and first call"):
        compiled = torch.compile(model, fullgraph=True, dynamic=False)
        actual = compiled(x)
        torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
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
    with tempfile.TemporaryDirectory(prefix="pytorch-compile-cache-") as directory:
        root = Path(directory)
        artifact_file = root / "compiler-cache.bin"
        for stage in ("cold", "restored"):
            cache = root / stage
            env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"), TRITON_CACHE_DIR=str(cache / "triton"))
            subprocess.run([sys.executable, "-u", "-c",
                            "import sys; from pathlib import Path; from main import run_in_process; "
                            "run_in_process(sys.argv[1], Path(sys.argv[2]))",
                            stage, str(artifact_file)], cwd=SOURCE_DIR, env=env, check=True)
    print("Finish")


if __name__ == "__main__":
    main()

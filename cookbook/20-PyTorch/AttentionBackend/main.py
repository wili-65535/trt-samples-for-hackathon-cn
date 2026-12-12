# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import print_environment, time_block

REPEATS = 30


def run_backend(backend, q, k, v, causal):
    with sdpa_kernel(backend):
        for _ in range(3):
            scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)
        torch.cuda.synchronize()
        with time_block(f"{backend.name}, sequence={q.size(2)}, causal={causal}, {REPEATS} calls"):
            for _ in range(REPEATS):
                output = scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)
            torch.cuda.synchronize()

        with profile(activities=[ProfilerActivity.CPU]) as profiler:
            scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)
        operators = [event.key for event in profiler.key_averages() if event.key.startswith("aten::_scaled_dot_product_")]
        print(f"{backend.name} profiler operators: {', '.join(operators)}")
    return output


@torch.inference_mode()
def main():
    print_environment()
    generator = torch.Generator(device="cuda").manual_seed(0)
    for sequence in (128, 512):
        q, k, v = (torch.randn(4, 8, sequence, 64, device="cuda", dtype=torch.float16, generator=generator) for _ in range(3))
        for causal in (False, True):
            expected = run_backend(SDPBackend.MATH, q, k, v, causal)
            actual = run_backend(SDPBackend.FLASH_ATTENTION, q, k, v, causal)
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-3)
            print(f"sequence={sequence}, causal={causal}, parity=PASS")
    print("Finish")


if __name__ == "__main__":
    main()

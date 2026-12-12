# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import make_input, make_model, print_environment, set_fp32_precision, time_block

BATCH = 64
REPEATS = 30


def run_case(name, model, x, *, tf32=False, amp=False):
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    torch.backends.cudnn.allow_tf32 = tf32
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        for _ in range(5):
            model(x)
        torch.cuda.synchronize()
        with time_block(f"{name}, {REPEATS} calls"):
            for _ in range(REPEATS):
                output = model(x)
            torch.cuda.synchronize()
    return output


@torch.inference_mode()
def benchmark():
    print_environment()
    set_fp32_precision()
    model = make_model()
    channels_last = deepcopy(model).to(memory_format=torch.channels_last)
    x = make_input(BATCH)
    # A single-channel NCHW tensor can already pass the channels_last contiguity check.
    x_channels_last = x.to(memory_format=torch.channels_last)
    print(f"Input strides: NCHW {x.stride()}, channels_last {x_channels_last.stride()}")
    expected = run_case("FP32 NCHW", model, x)
    for name, tf32, amp in (("FP32 channels_last", False, False), ("TF32 channels_last", True, False),
                            ("AMP FP16 channels_last", False, True)):
        probability, top1 = run_case(name, channels_last, x_channels_last, tf32=tf32, amp=amp)
        torch.testing.assert_close(probability.float(), expected[0], rtol=1e-2, atol=2e-3)
        torch.testing.assert_close(top1, expected[1], rtol=0, atol=0)
        error = (probability.float() - expected[0]).abs().max().item()
        print(f"{name}: max probability error={error:.3g}, Top-1 parity=PASS")


def main():
    # Clear driver and library overrides before importing torch in the benchmark process.
    os.environ.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)
    os.environ.pop("NVIDIA_TF32_OVERRIDE", None)
    process = get_context("spawn").Process(target=benchmark)
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"Precision benchmark exited with code {process.exitcode}")
    print("Finish")


if __name__ == "__main__":
    main()

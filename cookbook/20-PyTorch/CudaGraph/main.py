# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import GatedResidualClassifier, print_environment, set_fp32_precision, time_block

BATCH = 16
WIDTH = 4096
REPLAYS = 100


@torch.inference_mode()
def main():
    print_environment()
    set_fp32_precision()
    torch.manual_seed(0)
    model = GatedResidualClassifier(width=WIDTH).eval().cuda()
    inputs = [torch.randn(BATCH, WIDTH, device="cuda") for _ in range(2)]
    reference = [model(x) for x in inputs]
    assert not torch.equal(*reference), "Use two inputs with different predictions"
    static_input = inputs[0].clone()

    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        for _ in range(3):
            model(static_input)
    torch.cuda.current_stream().wait_stream(warmup)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with time_block("Capture CUDA Graph"):
        with torch.cuda.graph(graph):
            static_output = model(static_input)

    # Replay uses the addresses captured above. Update the input buffer in place.
    for index, (x, expected) in enumerate(zip(inputs, reference)):
        static_input.copy_(x)
        graph.replay()
        torch.testing.assert_close(static_output, expected, rtol=0, atol=0)
        print(f"Input {index + 1}, Top-1 parity=PASS")

    torch.cuda.synchronize()
    with time_block(f"{REPLAYS} CUDA Graph replays (input buffer already filled)"):
        for _ in range(REPLAYS):
            graph.replay()
        torch.cuda.synchronize()
    print("Finish")


if __name__ == "__main__":
    main()

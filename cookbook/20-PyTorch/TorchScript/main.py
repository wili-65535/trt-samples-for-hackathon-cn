# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from tempfile import TemporaryDirectory

import torch


class DataBranch(torch.nn.Module):

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.sum() > 0:
            return x + 2
        return x - 2


@torch.inference_mode()
def main():
    print(f"PyTorch {torch.__version__}")
    model = DataBranch().eval()
    positive = torch.ones(4)
    negative = -positive
    with TemporaryDirectory(prefix="cookbook-torchscript-") as directory:
        trace_path = str(Path(directory) / "trace.pt")
        script_path = str(Path(directory) / "script.pt")
        torch.jit.save(torch.jit.trace(model, (positive, )), trace_path)
        torch.jit.save(torch.jit.script(model), script_path)
        traced = torch.jit.load(trace_path, map_location="cpu")
        scripted = torch.jit.load(script_path, map_location="cpu")

        print("Loaded trace graph")
        print(traced.graph)
        print("Loaded script graph")
        print(scripted.graph)
        for x in (positive, negative):
            torch.testing.assert_close(scripted(x), model(x), rtol=0, atol=0)
        torch.testing.assert_close(traced(positive), model(positive), rtol=0, atol=0)
        trace_negative = traced(negative)
        torch.testing.assert_close(trace_negative, negative + 2, rtol=0, atol=0)
        assert not torch.equal(trace_negative, model(negative))
        print(f"Negative input, traced output {trace_negative.tolist()}, eager and scripted output {scripted(negative).tolist()}")
        print("Trace branch specialization and script correctness verified")
    print("Finish")


if __name__ == "__main__":
    main()

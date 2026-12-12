# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import sys
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import ATOL, NUM_CLASSES, RTOL, print_environment, set_fp32_precision, time_block

FEATURES = 256
BATCH = 64
WARMUP_STEPS = 3
TIMED_STEPS = 20


def train_step(model, optimizer, x, target):
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x), target)
    loss.backward()
    optimizer.step()
    return loss.detach()


def run_training(name, step, model, x, target):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    torch.cuda.synchronize()
    with time_block(f"{name} first step"):
        first_loss = step(model, optimizer, x, target)
        torch.cuda.synchronize()

    for _ in range(WARMUP_STEPS):
        step(model, optimizer, x, target)
    torch.cuda.synchronize()
    with time_block(f"{name} {TIMED_STEPS} warm steps"):
        for _ in range(TIMED_STEPS):
            final_loss = step(model, optimizer, x, target)
        torch.cuda.synchronize()
    return first_loss, final_loss


def main():
    print_environment()
    set_fp32_precision()
    torch.manual_seed(0)
    eager_model = nn.Sequential(nn.Linear(FEATURES, 512), nn.GELU(), nn.Linear(512, NUM_CLASSES)).cuda()
    compiled_model = deepcopy(eager_model)
    x = torch.randn(BATCH, FEATURES, device="cuda")
    target = torch.randint(NUM_CLASSES, (BATCH,), device="cuda")

    eager_losses = run_training("eager", train_step, eager_model, x, target)
    # AOTAutograd compiles the forward and backward regions; allow breaks at Python training boundaries.
    compiled_step = torch.compile(train_step, fullgraph=False, dynamic=False)
    compiled_losses = run_training("compiled", compiled_step, compiled_model, x, target)
    torch.testing.assert_close(compiled_losses, eager_losses, rtol=RTOL, atol=ATOL)
    for eager_param, compiled_param in zip(eager_model.parameters(), compiled_model.parameters()):
        assert eager_param.grad is not None and compiled_param.grad is not None
        torch.testing.assert_close(compiled_param.grad, eager_param.grad, rtol=RTOL, atol=ATOL)
        torch.testing.assert_close(compiled_param, eager_param, rtol=RTOL, atol=ATOL)
    assert eager_losses[1] < eager_losses[0], "Expected training to reduce loss"
    print(f"Loss {compiled_losses[0].item():.6f} -> {compiled_losses[1].item():.6f}, loss/gradient/parameter parity=PASS")
    print("Finish")


if __name__ == "__main__":
    main()

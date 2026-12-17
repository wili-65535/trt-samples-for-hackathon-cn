# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from typing import Tuple

import tensorrt.plugin as trtp
import torch


@trtp.register("resource_examples::AddRelu")
def add_relu_desc(x: trtp.TensorDesc, residual: trtp.TensorDesc) -> trtp.TensorDesc:
    return x.like()


@trtp.impl("resource_examples::AddRelu")
def add_relu_impl(x: trtp.Tensor, residual: trtp.Tensor, outputs: Tuple[trtp.Tensor], stream: int) -> None:
    with torch.cuda.stream(torch.cuda.ExternalStream(stream)):
        source = torch.as_tensor(x, device="cuda")
        skip = torch.as_tensor(residual, device="cuda")
        output = torch.as_tensor(outputs[0], device="cuda")
        torch.add(source, skip, out=output)
        output.relu_()

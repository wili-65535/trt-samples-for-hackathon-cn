# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import onnx_graphsurgeon as gs
from polygraphy.tools.plugin.subtool.replace import default_replace_with_plugin as replace_with_plugin


def get_matching_subgraphs(graph):
    pattern = gs.GraphPattern()
    x, residual = pattern.variable(), pattern.variable()
    added = pattern.add("add", "Add", inputs=[x, residual])
    output = pattern.add("relu", "Relu", inputs=[added])
    pattern.set_output_tensors([output])
    return [{
        "inputs": [tensor.name for tensor in match.inputs],
        "outputs": [tensor.name for tensor in match.outputs],
        "attributes": {"plugin_namespace": "resource_examples"},
    } for match in pattern.match_all(graph)]


def get_plugin_metadata():
    return {"name": "addRelu", "op": "AddRelu"}

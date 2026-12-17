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

import argparse
from datetime import timedelta
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tensorrt as trt
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensorrt_cookbook import CookbookErrorRecorder, TRTWrapperV1

WORLD_SIZE, EXPERTS_PER_RANK, TOP_K = 2, 2, 2
EXPERTS = WORLD_SIZE * EXPERTS_PER_RANK
SHARED_EXPERT_ID = EXPERTS
TOKENS, WIDTH, HIDDEN = 8, 64, 128
CAPACITY = WORLD_SIZE * TOKENS * TOP_K
BACKENDS = ("eager", "torch-tensorrt", "native", "aoti")
AOTI_PACKAGE = Path(__file__).resolve().parent / "output" / "expert-swiglu.pt2"


def swiglu(x, gate, up, down):
    return (torch.nn.functional.silu(x @ gate) * (x @ up)) @ down


class Expert(torch.nn.Module):
    def __init__(self, expert_id):
        super().__init__()
        rng = torch.Generator().manual_seed(690 + expert_id)
        self.register_buffer("gate", torch.randn(WIDTH, HIDDEN, generator=rng) / 16)
        self.register_buffer("up", torch.randn(WIDTH, HIDDEN, generator=rng) / 16)
        self.register_buffer("down", torch.randn(HIDDEN, WIDTH, generator=rng) / 16)

    def forward(self, x):
        return swiglu(x, self.gate, self.up, self.down)


class AOTIExpert(torch.nn.Module):
    def forward(self, gate, up, down, x):
        # Explicit weight inputs let one package serve all expert IDs on either GPU.
        return swiglu(x, gate, up, down)


@torch.no_grad()
def build_aoti_package():
    AOTI_PACKAGE.parent.mkdir(parents=True, exist_ok=True)
    with torch.cuda.device(0), TemporaryDirectory(prefix="aoti-", dir=AOTI_PACKAGE.parent) as directory:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        expert = Expert(0).cuda().eval()
        inputs = (expert.gate, expert.up, expert.down, torch.zeros(CAPACITY, WIDTH, device="cuda"))
        exported = torch.export.export(AOTIExpert().eval(), inputs)
        package = Path(directory) / AOTI_PACKAGE.name
        torch._inductor.aoti_compile_and_package(exported, package_path=str(package))
        package.replace(AOTI_PACKAGE)
    print(f"AOTI packaged {AOTI_PACKAGE.name}: {AOTI_PACKAGE.stat().st_size} B", flush=True)


class NativeExpert:
    def __init__(self, expert, logger):
        weights = tuple(getattr(expert, name).detach().cpu().numpy() for name in ("gate", "up", "down"))
        self.wrapper = TRTWrapperV1(logger=logger)
        self.wrapper.builder_config.clear_flag(trt.BuilderFlag.TF32)
        net = self.wrapper.network
        x = net.add_input("input", trt.float32, (CAPACITY, WIDTH))

        def project(tensor, weight):
            constant = net.add_constant(weight.shape, weight).get_output(0)
            return net.add_matrix_multiply(tensor, trt.MatrixOperation.NONE, constant, trt.MatrixOperation.NONE).get_output(0)

        gate, up, down = weights
        g = project(x, gate)
        sigmoid = net.add_activation(g, trt.ActivationType.SIGMOID).get_output(0)
        silu = net.add_elementwise(g, sigmoid, trt.ElementWiseOperation.PROD).get_output(0)
        gated = net.add_elementwise(silu, project(x, up), trt.ElementWiseOperation.PROD).get_output(0)
        y = project(gated, down)
        y.name = "output"
        assert self.wrapper.build([y])
        self.wrapper.runtime = trt.Runtime(logger)
        self.wrapper.engine = self.wrapper.runtime.deserialize_cuda_engine(self.wrapper.engine_bytes)
        assert self.wrapper.engine is not None
        self.wrapper.context = self.wrapper.engine.create_execution_context()
        assert self.wrapper.context is not None

    def __call__(self, x):
        output = torch.empty_like(x)
        context = self.wrapper.context
        assert context.set_tensor_address("input", x.data_ptr())
        assert context.set_tensor_address("output", output.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream(x.device).cuda_stream)
        return output


def make_case(name, rank):
    n_tokens = TOKENS - 3 if name == "uneven" and rank == 1 else TOKENS
    x = torch.randn(n_tokens, WIDTH, generator=torch.Generator().manual_seed(700 + rank))
    sequence = torch.arange(n_tokens)
    if name == "local":
        first = EXPERTS_PER_RANK * rank + sequence % EXPERTS_PER_RANK
        second = EXPERTS_PER_RANK * rank + (sequence + 1) % EXPERTS_PER_RANK
    elif name == "hot_rank":
        first, second = sequence % EXPERTS_PER_RANK, (sequence + 1) % EXPERTS_PER_RANK
    else:
        first = sequence % EXPERTS
        second = (sequence + EXPERTS_PER_RANK) % EXPERTS
    # Deterministic router logits make the four dispatch patterns reproducible.
    logits = torch.full((n_tokens, EXPERTS), -4.0)
    logits.scatter_(1, first[:, None], 2.0)
    logits.scatter_(1, second[:, None], 1.0)
    return x, logits


def dense_reference(x, logits):
    values, chosen = logits.topk(TOP_K, dim=-1)
    scores = values.softmax(dim=-1)
    result = torch.zeros_like(x)
    for expert_id in range(EXPERTS):
        weight = (scores * (chosen == expert_id)).sum(dim=-1, keepdim=True)
        result += Expert(expert_id)(x) * weight
    return result


def exchange(tensor, outgoing, incoming):
    received = tensor.new_empty((sum(incoming), *tensor.shape[1:]))
    dist.all_to_all_single(received, tensor, output_split_sizes=incoming, input_split_sizes=outgoing)
    return received


def route_tokens(x, logits):
    values, chosen = logits.topk(TOP_K, dim=-1)
    scores = values.softmax(dim=-1).flatten()
    token_ids = torch.arange(x.shape[0], device=x.device).repeat_interleave(TOP_K)
    return scores, chosen.flatten(), token_ids


def run_expert(expert, tokens):
    # Both TensorRT backends use a fixed batch capacity. Only the valid prefix is read back.
    padded = tokens.new_zeros((CAPACITY, WIDTH))
    padded[:tokens.shape[0]] = tokens
    return expert(padded)[:tokens.shape[0]]


def run_routed_experts(tokens, expert_ids, first_expert_id, experts):
    output = torch.empty_like(tokens)
    for expert_id, expert in enumerate(experts, start=first_expert_id):
        selected = (expert_ids == expert_id).nonzero().flatten()
        if selected.numel():
            output[selected] = run_expert(expert, tokens[selected])
    return output


def combine(x, token_ids, scores, expert_outputs):
    return torch.zeros_like(x).index_add_(0, token_ids, expert_outputs * scores[:, None])


def single_gpu_moe(x, logits, experts):
    scores, expert_ids, token_ids = route_tokens(x, logits)
    routed = run_routed_experts(x[token_ids], expert_ids, 0, experts)
    return combine(x, token_ids, scores, routed)


def distributed_moe(x, logits, rank, local_experts):
    scores, expert_ids, token_ids = route_tokens(x, logits)
    owners = expert_ids // EXPERTS_PER_RANK
    permutation = owners.argsort(stable=True)
    token_ids = token_ids[permutation]

    send_counts = torch.stack([(owners == peer).sum() for peer in range(WORLD_SIZE)])
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts)
    outgoing, incoming = send_counts.tolist(), recv_counts.tolist()
    received_x = exchange(x[token_ids], outgoing, incoming)
    received_experts = exchange(expert_ids[permutation], outgoing, incoming)
    processed = run_routed_experts(received_x, received_experts, rank * EXPERTS_PER_RANK, local_experts)
    returned = exchange(processed, incoming, outgoing)
    # The reply traverses the same segments in reverse, so source-side token IDs still apply.
    output = combine(x, token_ids, scores[permutation], returned)
    return output, outgoing, incoming


def probe_moe_layer():
    recorder = CookbookErrorRecorder()
    wrapper = TRTWrapperV1(callback_object_dict={"error_recorder": recorder})
    net = wrapper.network
    hidden = net.add_input("hidden", trt.float16, (1, TOKENS, WIDTH))
    ids = net.add_input("ids", trt.int32, (1, TOKENS, TOP_K))
    scores = net.add_input("scores", trt.float16, (1, TOKENS, TOP_K))
    layer = net.add_moe(hidden, ids, scores)
    if layer is not None:
        experts = [Expert(i) for i in range(EXPERTS)]
        weights = [np.stack([getattr(expert, name).numpy() for expert in experts]).astype(np.float16)
                   for name in ("gate", "up", "down")]
        constants = [net.add_constant(w.shape, w).get_output(0) for w in weights]
        layer.set_gated_weights(*constants, trt.MoEActType.SILU)
        output = layer.get_output(0)
        output.name = "output"
        if wrapper.build([output]):
            x, logits = make_case("mixed", 0)
            values, chosen = logits.topk(TOP_K, dim=-1)
            wrapper.setup({"hidden": x.half().numpy()[None], "ids": chosen.int().numpy()[None],
                           "scores": values.softmax(dim=-1).half().numpy()[None]})
            wrapper.infer(b_print_io=False)
            actual = torch.from_numpy(wrapper.buffer["output"][0][0]).float()
            torch.testing.assert_close(actual, dense_reference(x, logits), atol=2e-4, rtol=3e-3)
            print("Native IMoELayer: one-GPU numerical probe passed", flush=True)
            return

    errors = [description for _, description in recorder.error_list]
    if torch.cuda.get_device_capability() == (12, 0) and any("SM 12.x not yet supported" in error for error in errors):
        print("Native IMoELayer unavailable on this SM120:", *errors, sep="\n", flush=True)
        return
    raise RuntimeError(f"Unexpected native IMoELayer failure: {errors}")


def make_experts(backend, device_index, expert_ids):
    experts = [Expert(expert_id).eval() for expert_id in expert_ids]
    if backend == "native":
        logger = trt.Logger(trt.Logger.WARNING)
        return [NativeExpert(expert, logger) for expert in experts]
    experts = [expert.cuda() for expert in experts]
    if backend == "eager":
        return experts
    if backend == "aoti":
        package = torch._inductor.aoti_load_package(str(AOTI_PACKAGE), device_index=device_index, run_single_threaded=True)
        print(f"AOTI loaded {AOTI_PACKAGE.name} on cuda:{device_index} for expert IDs {list(expert_ids)}", flush=True)
        return [partial(package, expert.gate, expert.up, expert.down) for expert in experts]

    import torch_tensorrt

    example = torch.zeros(CAPACITY, WIDTH, device="cuda")
    engines = []
    for expert in experts:
        exported = torch.export.export(expert, (example,))
        compiled = torch_tensorrt.dynamo.compile(exported, inputs=[example], device=f"cuda:{device_index}",
                                                  require_full_compilation=True, disable_tf32=True)
        engine_calls = [node.target for node in compiled.graph.nodes if node.op == "call_module"]
        assert len(engine_calls) == 1 and hasattr(compiled.get_submodule(engine_calls[0]), "engine"), compiled.graph
        engines.append(compiled)
    return engines


def check_outputs(x, logits, gpu_x, routed, shared_expert):
    # The shared branch processes the original local tokens, outside all-to-all.
    shared = run_expert(shared_expert, gpu_x)
    expected_routed = dense_reference(x, logits)
    expected_shared = Expert(SHARED_EXPERT_ID)(x)
    assert torch.all(expected_shared.abs().amax(dim=1) > 0)
    for actual, expected in ((routed, expected_routed), (shared, expected_shared),
                             (routed + shared, expected_routed + expected_shared)):
        torch.testing.assert_close(actual.cpu(), expected, atol=2e-6, rtol=2e-4)


@torch.no_grad()
def run_rank(rank, rendezvous, backends):
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=WORLD_SIZE,
                            timeout=timedelta(seconds=120), device_id=torch.device("cuda", rank))
    first = rank * EXPERTS_PER_RANK
    expert_ids = (*range(first, first + EXPERTS_PER_RANK), SHARED_EXPERT_ID)
    try:
        for backend in backends:
            *experts, shared_expert = make_experts(backend, rank, expert_ids)
            for case in ("local", "mixed", "hot_rank", "uneven"):
                x, logits = make_case(case, rank)
                gpu_x = x.cuda()
                routed, outgoing, incoming = distributed_moe(gpu_x, logits.cuda(), rank, experts)
                check_outputs(x, logits, gpu_x, routed, shared_expert)
                peer = 1 - rank
                if case == "local":
                    assert outgoing[peer] == incoming[peer] == 0
                elif case == "hot_rank":
                    assert sum(incoming) == (2 * TOKENS * TOP_K if rank == 0 else 0)
                else:
                    assert outgoing[peer] and incoming[peer]
                row_bytes = WIDTH * x.element_size()
                payload = outgoing[peer] * (row_bytes + torch.int64.itemsize) + incoming[peer] * row_bytes
                print(f"{backend} {case} rank {rank}: send={outgoing}, receive={incoming}, remote payload={payload} B; "
                      "routed-only and routed + shared verified", flush=True)
            dist.barrier()
    finally:
        dist.destroy_process_group()


@torch.no_grad()
def run_single_gpu(backends):
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    for backend in backends:
        *experts, shared_expert = make_experts(backend, 0, (*range(EXPERTS), SHARED_EXPERT_ID))
        for case, input_variant in (("mixed", 0), ("hot_rank", 0), ("uneven", 1)):
            x, logits = make_case(case, input_variant)
            gpu_x = x.cuda()
            routed = single_gpu_moe(gpu_x, logits.cuda(), experts)
            check_outputs(x, logits, gpu_x, routed, shared_expert)
            print(f"{backend} {case} single GPU: {x.shape[0]} tokens, routed-only and routed + shared verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Verify single- and two-GPU MoE with and without a shared expert.")
    parser.add_argument("--backend", choices=("all", *BACKENDS), default="all")
    parser.add_argument("--mode", choices=("all", "single", "distributed"), default="all")
    parser.add_argument("--aoti-load-only", action="store_true", help=f"load the existing AOTI package from output/{AOTI_PACKAGE.name}")
    args = parser.parse_args()
    device_count = torch.cuda.device_count()
    if device_count == 0:
        print("Skip: a visible CUDA device is required")
        return

    if args.mode == "distributed" and device_count < WORLD_SIZE:
        print("Skip distributed MoE: two visible CUDA devices are required")
        return
    backends = BACKENDS if args.backend == "all" else (args.backend,)
    if args.aoti_load_only and "aoti" not in backends:
        parser.error("--aoti-load-only requires the AOTI backend")
    if "aoti" in backends:
        if not args.aoti_load_only:
            build_aoti_package()
        elif not AOTI_PACKAGE.is_file():
            parser.error(f"package not found: {AOTI_PACKAGE}; run once without --aoti-load-only")
    if args.mode in ("all", "distributed"):
        if device_count >= WORLD_SIZE:
            with TemporaryDirectory(prefix="expert_parallel_") as directory:
                rendezvous = (Path(directory) / "nccl").as_uri()
                mp.spawn(run_rank, args=(rendezvous, backends), nprocs=WORLD_SIZE, join=True)
        else:
            print("Skip distributed MoE: two visible CUDA devices are required")
    if args.mode in ("all", "single"):
        run_single_gpu(backends)
    if "native" in backends:
        with torch.cuda.device(0):
            probe_moe_layer()
    print("Finish")


if __name__ == "__main__":
    main()

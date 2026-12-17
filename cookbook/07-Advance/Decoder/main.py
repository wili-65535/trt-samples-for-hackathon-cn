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

import json
from pathlib import Path

import onnx
import onnxruntime as ort
import tensorrt as trt
import torch

OUTPUT = Path(__file__).resolve().parent / "output"
HEADS, HEAD_WIDTH, VOCAB = 2, 8, 32
WIDTH = HEADS * HEAD_WIDTH
MAX_PAST = 12
INPUTS = ("tokens", "past_key", "past_value")
OUTPUTS = ("logits", "present_key", "present_value")
PREFILL, DECODE, VERIFY = 0, 1, 2


class Decoder(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding = torch.nn.Embedding(VOCAB, WIDTH)
        self.position_embedding = torch.nn.Embedding(MAX_PAST + 3, WIDTH)
        self.qkv = torch.nn.Linear(WIDTH, 3 * WIDTH)
        self.proj = torch.nn.Linear(WIDTH, WIDTH)
        self.norm = torch.nn.LayerNorm(WIDTH)
        self.lm_head = torch.nn.Linear(WIDTH, VOCAB)

    def forward(self, tokens, past_key, past_value):
        n_tokens = tokens.shape[0]
        n_past = past_key.shape[1]
        positions = torch.arange(n_tokens, device=tokens.device) + n_past
        hidden = self.token_embedding(tokens) + self.position_embedding(positions)
        query, key, value = self.qkv(hidden).reshape(n_tokens, 3, HEADS, HEAD_WIDTH).permute(1, 2, 0, 3).unbind()
        key = torch.cat((past_key, key), dim=1)
        value = torch.cat((past_value, value), dim=1)
        key_positions = torch.arange(key.shape[1], device=tokens.device)
        # Both prefill and decode build the mask from absolute positions in the same graph.
        future = key_positions[None, :] > positions[:, None]
        scores = (query @ key.transpose(-2, -1)) * HEAD_WIDTH**-0.5
        attended = scores.masked_fill(future, -1e9).softmax(dim=-1) @ value
        attended = attended.transpose(0, 1).reshape(n_tokens, WIDTH)
        return self.lm_head(self.norm(hidden + self.proj(attended))), key, value


def empty_cache(device):
    return tuple(torch.empty((HEADS, 0, HEAD_WIDTH), device=device) for _ in range(2))


def export_model(model, path):
    q = torch.export.Dim("query_length", min=1, max=MAX_PAST)
    p = torch.export.Dim("past_length", min=0, max=MAX_PAST)
    example = (torch.tensor([2, 3, 4], dtype=torch.int32), *(torch.zeros(HEADS, 4, HEAD_WIDTH) for _ in range(2)))
    exported = torch.export.export(model, example, dynamic_shapes=({0: q}, {1: p}, {1: p}), strict=False)
    torch.onnx.export(exported, (), path, input_names=INPUTS, output_names=OUTPUTS,
                      opset_version=18, dynamo=True, external_data=False)
    onnx.checker.check_model(path)


def build_engine(onnx_path, plan_path, logger):
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))

    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    # Each tuple contains the min/opt/max for this profile.
    profiles = (((1, 4, MAX_PAST), (0, 0, 0)), ((1, 1, 1), (1, 5, MAX_PAST)),
                ((2, 3, 3), (1, 5, MAX_PAST)))
    for query, past in profiles:
        profile = builder.create_optimization_profile()
        profile.set_shape("tokens", *((length,) for length in query))
        for name in INPUTS[1:]:
            profile.set_shape(name, *((HEADS, length, HEAD_WIDTH) for length in past))
        if config.add_optimization_profile(profile) < 0:
            raise RuntimeError("Could not add optimization profile")
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("Could not build decoder engine")
    plan_path.write_bytes(bytes(plan))


class TensorRTDecoder:

    def __init__(self, engine):
        self.context = engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Could not create execution context")
        # TensorRT still needs a non-null address for an empty input tensor.
        self.empty_bindings = {name: torch.empty(1, device="cuda") for name in INPUTS[1:]}

    def run(self, tokens, cache):
        stream = torch.cuda.current_stream().cuda_stream
        profile = PREFILL
        if cache[0].shape[1]:
            profile = DECODE if tokens.shape[0] == 1 else VERIFY
        if profile != self.context.active_optimization_profile:
            assert self.context.set_optimization_profile_async(profile, stream)
        assert self.context.active_optimization_profile == profile

        for name, tensor in zip(INPUTS, (tokens, *cache)):
            assert self.context.set_input_shape(name, tensor.shape), (name, tensor.shape)
            address = tensor.data_ptr() if tensor.numel() else self.empty_bindings[name].data_ptr()
            assert self.context.set_tensor_address(name, address)

        outputs = []
        for name in OUTPUTS:
            shape = tuple(self.context.get_tensor_shape(name))
            assert all(length >= 0 for length in shape), (name, shape)
            output = torch.empty(shape, dtype=torch.float32, device="cuda")
            assert self.context.set_tensor_address(name, output.data_ptr())
            outputs.append(output)

        assert self.context.execute_async_v3(stream)
        return outputs[0], tuple(outputs[1:])


def verify(result, reference):
    logits, cache = result
    ref_logits, ref_cache = reference
    torch.testing.assert_close(logits.cpu(), ref_logits.cpu(), rtol=1e-4, atol=1e-5)
    for actual, expected in zip(cache, ref_cache):
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=1e-4, atol=1e-5)


def verify_onnx(session, tokens, cache, result):
    inputs = dict(zip(INPUTS, (tokens.cpu().numpy(), *(tensor.cpu().numpy() for tensor in cache))))
    logits, key, value = (torch.from_numpy(array) for array in session.run(list(OUTPUTS), inputs))
    verify(result, (logits, (key, value)))


def decode_step(decoder, model, session, new_tokens, history, cache):
    tokens = torch.tensor(new_tokens, dtype=torch.int32, device="cuda")
    result = decoder.run(tokens, cache)
    # Recompute the complete sequence in eager with an empty cache on each step.
    full_tokens = torch.tensor(history, dtype=torch.int32)
    logits, key, value = model(full_tokens, *empty_cache("cpu"))
    verify(result, (logits[-len(new_tokens):], (key, value)))
    verify_onnx(session, tokens, cache, result)
    return result


def case_prefill_and_decode(decoder, model, session):
    print("single TensorRT engine, full prefill and incremental decode")
    prompt = (1, 3, 5, 7)
    _, cache = decode_step(decoder, model, session, prompt, prompt, empty_cache("cuda"))
    print(f"prefill: profile={decoder.context.active_optimization_profile}, tokens={len(prompt)}, KV={cache[0].shape[1]}")
    history = prompt
    for token in (9, 11, 13):
        history += (token,)
        _, cache = decode_step(decoder, model, session, (token,), history, cache)
        print(f"decode: profile={decoder.context.active_optimization_profile}, token={token}, KV={cache[0].shape[1]}")
    print("logits and K/V match eager full-sequence replay and ONNX Runtime")


def case_prefix_reuse(decoder, model, session):
    print("two requests share a read-only prefix")
    prefixes = {}
    processed, saved = 0, 0

    def get_prefix(tokens):
        nonlocal processed, saved
        if tokens in prefixes:
            saved += len(tokens)
            print(f"prefix hit: {tokens}, skipped prefill tokens={len(tokens)}")
        else:
            _, prefixes[tokens] = decode_step(decoder, model, session, tokens, tokens, empty_cache("cuda"))
            processed += len(tokens)
            print(f"prefix miss: {tokens}, prefilled tokens={len(tokens)}")
        return prefixes[tokens]

    prefix = (2, 4, 6, 8)
    cache_a = get_prefix(prefix)
    snapshot = tuple(tensor.clone() for tensor in cache_a)
    cache_b = get_prefix(prefix)
    assert cache_a is cache_b
    history_a = history_b = prefix

    # Interleave requests. Concat returns new K/V buffers owned by each request.
    for a, b in ((10, 11), (12, 13)):
        history_a += (a,)
        history_b += (b,)
        logits_a, cache_a = decode_step(decoder, model, session, (a,), history_a, cache_a)
        logits_b, cache_b = decode_step(decoder, model, session, (b,), history_b, cache_b)

    for history, state in ((history_a, (logits_a, cache_a)), (history_b, (logits_b, cache_b))):
        replay = decoder.run(torch.tensor(history, dtype=torch.int32, device="cuda"), empty_cache("cuda"))
        verify(state, (replay[0][-1:], replay[1]))
    for shared, before, left, right in zip(prefixes[prefix], snapshot, cache_a, cache_b):
        torch.testing.assert_close(shared, before, rtol=0, atol=0)
        torch.testing.assert_close(left[:, :len(prefix)], shared, rtol=0, atol=0)
        torch.testing.assert_close(right[:, :len(prefix)], shared, rtol=0, atol=0)
        assert left.data_ptr() != right.data_ptr()
        assert not torch.equal(left[:, len(prefix):], right[:, len(prefix):])

    changed = prefix[:-1] + (prefix[-1] + 1,)
    changed_cache = get_prefix(changed)
    assert changed_cache is not prefixes[prefix]
    assert processed == len(prefix) + len(changed) and saved == len(prefix)
    print(f"processed={processed}, saved={saved} prefill tokens; both continuations match full TensorRT replay")



def case_speculative(decoder, model):
    print("greedy speculative verification and KV rollback")
    prompt = (1, 3, 5, 7)

    def target(tokens, cache):
        return decoder.run(torch.tensor(tokens, dtype=torch.int32, device="cuda"), cache)

    first_logits, first_cache = target(prompt, empty_cache("cuda"))
    baseline, baseline_cache = [], first_cache
    logits = first_logits
    for _ in range(3):
        token = int(logits[-1].argmax())
        baseline.append(token)
        logits, baseline_cache = target((token,), baseline_cache)
    baseline_logits = logits

    # Deliberately perturb the draft in two cases so acceptance and rollback can be tested.
    for expected_accepted in (3, 1, 0):
        draft = baseline.copy()
        if expected_accepted < len(draft):
            draft[expected_accepted] = (draft[expected_accepted] + 1) % VOCAB
        draft_logits, draft_cache = target(draft, first_cache)
        assert decoder.context.active_optimization_profile == VERIFY
        predictions = torch.cat((first_logits[-1:], draft_logits[:-1])).argmax(dim=-1).tolist()
        accepted = next((i for i, (proposal, prediction) in enumerate(zip(draft, predictions))
                         if proposal != prediction), len(draft))
        assert accepted == expected_accepted

        generated = draft[:accepted]
        logits = draft_logits[-1:]
        cache = draft_cache
        calls = 1
        if accepted < len(draft):
            # TensorRT expects contiguous K/V inputs, so a truncated view is materialized.
            end = len(prompt) + accepted
            cache = tuple(tensor[:, :end].contiguous() for tensor in draft_cache)
            logits = first_logits[-1:] if not accepted else draft_logits[accepted - 1:accepted]
            while len(generated) < len(draft):
                token = int(logits[-1].argmax())
                generated.append(token)
                logits, cache = target((token,), cache)
                calls += 1
        assert generated == baseline
        verify((logits, cache), (baseline_logits, baseline_cache))
        full = torch.tensor(prompt + tuple(generated), dtype=torch.int32)
        eager_logits, key, value = model(full, *empty_cache("cpu"))
        verify((logits, cache), (eager_logits[-1:], (key, value)))
        print(f"accepted={accepted}/3, target calls={calls} (greedy=3), tokens and K/V verified")


def case_guided(decoder, model):
    print("JSON token grammar and KV catch-up")
    prompt = (1, 3, 5)
    fragments = {20: "{", 21: '"value"', 22: ":", 23: "true", 24: "false", 25: "}"}
    forced_prefix = (20, 21, 22)
    allowed = (23, 24)

    def target(tokens, cache):
        return decoder.run(torch.tensor(tokens, dtype=torch.int32, device="cuda"), cache)

    def select(logits, legal):
        constrained = torch.full_like(logits, -torch.inf)
        constrained[list(legal)] = logits[list(legal)]
        # Every other token is suppressed before greedy selection.
        assert int(torch.isfinite(constrained).sum()) == len(legal)
        token = int(constrained.argmax())
        assert token in legal
        return token

    initial_logits, initial_cache = target(prompt, empty_cache("cuda"))
    results = []
    for catch_up in (False, True):
        cache, logits = initial_cache, initial_logits
        generated = []
        calls = 0
        if catch_up:
            logits, cache = target(forced_prefix, cache)
            assert decoder.context.active_optimization_profile == VERIFY
            generated.extend(forced_prefix)
            calls += 1
        else:
            for forced in forced_prefix:
                token = select(logits[-1], (forced,))
                logits, cache = target((token,), cache)
                generated.append(token)
                calls += 1
        for legal in (allowed, (25,)):
            token = select(logits[-1], legal)
            logits, cache = target((token,), cache)
            generated.append(token)
            calls += 1

        parsed = json.loads("".join(fragments[t] for t in generated))
        assert set(parsed) == {"value"} and isinstance(parsed["value"], bool)
        full = torch.tensor(prompt + tuple(generated), dtype=torch.int32)
        expected, key, value = model(full, *empty_cache("cpu"))
        verify((logits, cache), (expected[-1:], (key, value)))
        results.append((generated, logits, cache, calls))
        print(f"catch_up={catch_up}, target calls={calls}, JSON={parsed}")

    baseline, batched = results
    assert baseline[0] == batched[0] and (baseline[3], batched[3]) == (5, 3)
    verify(batched[1:3], baseline[1:3])
    print("Guided decoding: JSON, logits and KV match across both routes")

@torch.inference_mode()
def main():
    OUTPUT.mkdir(exist_ok=True)
    onnx_path, plan_path = OUTPUT / "decoder.onnx", OUTPUT / "decoder.plan"

    torch.manual_seed(0)
    model = Decoder().eval()
    export_model(model, onnx_path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])

    logger = trt.Logger(trt.Logger.WARNING)
    build_engine(onnx_path, plan_path, logger)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan_path.read_bytes())
    if engine is None or engine.num_optimization_profiles != 3:
        raise RuntimeError("Expected one decoder engine with three profiles")
    decoder = TensorRTDecoder(engine)
    with torch.cuda.stream(torch.cuda.Stream()):
        case_prefill_and_decode(decoder, model, session)
        case_prefix_reuse(decoder, model, session)
        case_speculative(decoder, model)
        case_guided(decoder, model)


if __name__ == "__main__":
    main()

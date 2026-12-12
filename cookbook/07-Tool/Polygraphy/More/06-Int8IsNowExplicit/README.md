# Explicit INT8 quantization

Compare FP32 and INT8 QAT models using the same TensorRT builder configuration. The INT8 model carries quantization scales in its ONNX graph.

```bash
python3 main.py
```

## Quantization lives in the graph now

```
float model:  12 nodes, QuantizeLinear 0, DequantizeLinear 0
QAT model  :  28 nodes, QuantizeLinear 8, DequantizeLinear 8
```

`QuantizeLinear` / `DequantizeLinear` pairs carry the scales as initializers, put
there by a quantization toolkit (NVIDIA ModelOpt, `pytorch-quantization`, or QAT).
**Nothing is passed to the builder** — the difference between the two engines is
entirely a property of the two ONNX files.

This is the same move FP16 made: from a builder flag to a declaration in the
graph. See [`../05-BuildNetworkByHand/`](../05-BuildNetworkByHand/README.md).

## Comparing a quantized engine

```
max |float - qat| on logits : 9.9610   <- INT8 is supposed to differ
same predicted class        : True     <- the question that actually matters
```

`CompareFunc.simple` with any sane tolerance fails here, and it should: the
quantized model computes something different on purpose. For a classifier the
useful question is whether the ranking survives, which is what
[`../02-ComparingBackends/`](../02-ComparingBackends/README.md) reaches for
`PostprocessFunc.top_k` + `CompareFunc.indices` to answer.

## Related

+ [`../05-BuildNetworkByHand/`](../05-BuildNetworkByHand/README.md) — the same move for FP16.
+ [`../04-ExtendInterop/`](../04-ExtendInterop/README.md) — the full list of surviving `BuilderFlag`s.
+ Cookbook skill `trt-strong-typing-migration`.

# INT4 反量化权重的布局改写

在本目录执行 `python3 main.py`。例子构造一个 ONNX MatMul，包含 block size 为 64 的有符号 INT4 权重，激活与 scale 为 FP16。使用 ModelOpt 的 `transpose_dequantize_linear_weights` 对照两份图。

| 内容 | 原图 | 改写后 |
| --- | --- | --- |
| INT4 权重存储形状 | `[128, 96]` | `[96, 128]` |
| scale / zero point 形状 | `[2, 96]` | `[96, 2]` |
| `DequantizeLinear.axis` | 0 | 1 |
| MatMul 看到的浮点权重形状 | `[128, 96]` | `[128, 96]`，由 DQ 后的 Transpose 恢复 |

改写后先用 GraphSurgeon 排好节点顺序，再运行 ONNX checker。脚本直接检查了量化常量和轴值，用关闭图优化的 ONNX Runtime CPU 比较两图输出，并用 NumPy 展开块 scale 得到独立参考。最后分别报告 TensorRT parser、builder 和实际推理结果，构建成功的 plan 会保存后重新加载，再和 ORT 比对。ONNX 和 plan 都保留在 `output/`。

实测于 RTX PRO 5000（SM120）、TensorRT 11.3.0.99。两份 ONNX 在 ORT CPU 上输出逐元素一致；TensorRT 两份模型均可解析、构建并推理，相对 ORT 的最大绝对误差均为 0.00390625。这个输入验证布局兼容性和数值等价。

[上游 ModelOpt 改写](https://github.com/NVIDIA/Model-Optimizer/blob/d51201bb7cd3055a04487778e509e568115c2729/modelopt/onnx/graph_surgery/dq_transpose.py) · [ONNX DequantizeLinear](https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html)

# ONNX 算子表示

运行 `python3 main.py` 导出两份 GQA 图，并用 ONNX checker 校验。

- `output/standard.onnx` 使用标准算子表达因果 attention，并将两路 KV head 扩展到四路 query head。
- `output/ort_gqa.onnx` 用 `com.microsoft::GroupQueryAttention` 表达同一个固定形状的前缀路径。

[ModelOpt 上游 GQA 改写](https://github.com/NVIDIA/Model-Optimizer/blob/d51201bb7cd3055a04487778e509e568115c2729/modelopt/onnx/graph_surgery/gqa_replacement.py)

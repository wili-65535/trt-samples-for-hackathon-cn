# 单 engine 的 prefill、decode 与前缀 KV 复用

运行 `python3 main.py`。例子用随机初始化的小型因果 decoder，包含两头 attention、位置嵌入和一个词表投影。脚本导出 ONNX、构建一个原生 TensorRT plan，再从文件反序列化，用同一个 execution context 跑两种工作流。模型、输入 token 和权重由脚本生成。

## R16 单 engine 切换 profile

| Profile | 阶段     | 本次 token 数 min/opt/max | 已缓存 token 数 min/opt/max |
| ------- | -------- | ------------------------- | --------------------------- |
| 0       | Prefill  | 1 / 4 / 12                | 0 / 0 / 0                   |
| 1       | Decode   | 1 / 1 / 1                 | 1 / 5 / 12                  |
| 2       | 投机验证 | 2 / 3 / 3                 | 1 / 5 / 12                  |

Prefill 传入长度为零的 K/V。Decode 每次读入上一步的 K/V 并追加一个 token。两段共用同一张图，因果 mask 由绝对位置生成，位置起点取当前 K/V 长度。切换 profile、设置输入形状和执行推理使用同一个 CUDA stream。

脚本从 4 个 prompt token 开始，再喂入 3 个固定的后续 token。每步检查实际 profile，并把 logits 和完整 K/V 分别与 PyTorch eager 全序列重算、同份 ONNX 的 ONNX Runtime 增量执行核对。

## R17 跨请求复用前缀

前缀表以完整 token 序列为键。第一次请求执行 prefill 并登记 K/V，第二次请求命中同一个前缀。两个请求交替追加不同 token，共享的前缀保持只读，各自持有新产生的 K/V。脚本检查两路输出与完整重跑一致、前缀内容未被修改、同长度但内容不同的前缀会 miss。

本例按 token 统计省掉的 prefill 工作量。KV 以普通张量保存在进程中，拼接时生成新的连续 K/V。上游 Edge-LLM 使用分页池，适用于需要进一步研究页面生命周期和更长序列的场景。

## R24 Greedy 投机解码

用确定性的测试提案覆盖接受 3、1、0 个 token。Target 一次用 profile 2 验证三个提案，只提交最长一致前缀。拒绝时截断候选 K/V，再用 greedy 单步补齐。输出 token 和 K/V 与普通 greedy 及 eager 全量重算对照。提案由基线 token 加可控扰动构造，用于验证接受和回退语义，target 调用次数单独统计。

## R30 Grammar-guided decoding 和 KV catch-up

用一个小型 JSON token 语法生成含单个布尔值字段的对象。遇到选择点时，把其他 token 的 logits 设为负无穷，再做 greedy 选择。固定的三 token 对象前缀可以逐个送入，也可以用 profile 2 一次送入以更新 KV。比较两路的 JSON、最终 logits、完整 K/V 和 target 调用次数，并与全序列 eager 对照。

[Edge-LLM 引导解码](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/features/guided-decoding.html)

`output/decoder.onnx` 和 `output/decoder.plan` 在每次运行前删除并重新生成。需要 PyTorch、ONNX、ONNX Runtime、TensorRT 和 CUDA GPU。

[TensorRT optimization profile](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/dynamic-shapes-basics.html) · [Edge-LLM 前缀 KV cache](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/e2ade51cba92cbecfa79ed01d6633a295ee3e53f/docs/source/user_guide/features/kv-cache-reuse.md)

# Eager 双流

进入本目录执行 `python3 main.py`。两个分支都是普通的 PyTorch 模块。单流执行通过模型的 `forward` 调用两路，双流执行由 [RunBranches](../common.py) 在分支入口和拼接前用 CUDA event 同步。代码会记录跨流使用的输入及分支输出的生命周期。

输出包含两档 batch 的完整数值校验和稳态请求延迟。Eager 下的 event 和 Python 提交开销计入结果。模型和测量口径见[多 stream 总览](../README.md)。

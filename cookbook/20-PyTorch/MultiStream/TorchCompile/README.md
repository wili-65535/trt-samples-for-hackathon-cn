# torch.compile 编译显式双流

进入本目录执行 `python3 main.py`。两条路线都用 `torch.compile(fullgraph=True, dynamic=False)` 编译完整模型。`ExplicitStreams.forward` 用 CUDA stream 上下文指定分支 A 的流，定义输入就绪和输出汇合的 event。单流路线使用相同权重与输入。关闭 Inductor 的 CUDA Graph，以便直接比较流调度。

`fullgraph=True` 会在无法捕获 stream API 时直接报错。版本范围与实测见[多 stream 总览](../README.md)。

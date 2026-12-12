# Data-Dependent Compute

四个请求的输入 shape 都是 `[6, 2]`。程序根据第一列的值筛出行，再对这些行逐元素平方。实际选出的行数分别为 0、2、4 和 6，因此下游输入和最终输出的 shape 都依赖于输入内容。

```bash
python3 main.py
```

## 变长输出

`nonzero → index_select → square` 在 eager、`torch.compile(fullgraph=True, dynamic=False)`、`torch.export` 和 AOTInductor 上执行同一计算。示例打印每次请求的输出 shape，并校验内容。
`dynamic=False` 固定输入形状，导出的图仍可用运行时符号表示被选中行数。能否继续编译取决于下游算子能否处理这个符号。[PyTorch 数据依赖符号](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/dynamic_shapes_backed_unbacked.html)

## 固定容量与 CUDA Graph

普通 CUDA `nonzero` 会同步主机取得输出长度。预分配 `out=` 可以提供存储，CUDA Graph capture 还要求固定的 shape 和地址。这里用 `nonzero_static(size=4)`，下游始终处理 `[4, 2]` 缓冲区并把 padding 行置零，有效长度同时作为 GPU 标量输出。[NonZero 文档](https://docs.pytorch.org/docs/stable/generated/torch.nonzero.html) · [CUDA Graph 语义](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)

四次请求复用同一张图。示例在 replay 结束后读取计数并校验结果。请求超出容量时，固定缓冲区只含前 4 行，程序在 capture 外用 eager 重跑，从而返回完整结果。若业务能给出行数上界，容量可设为该上界，下游也可继续在 GPU 上消费缓冲区和有效长度。[固定容量 NonZero](https://docs.pytorch.org/docs/stable/generated/torch.nonzero_static.html)

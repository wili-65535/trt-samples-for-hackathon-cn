# 单卡和双卡 MoE

运行 `python3 main.py`，自动运行当前 GPU 数量支持的模式。也可以用 `--mode single` 或 `--mode distributed` 只运行单卡或双卡部分。`--backend eager`、`--backend torch-tensorrt`、`--backend native` 或 `--backend aoti` 可单独选择一条计算路线。

| 模式                                     | 路由 expert                                                 | Shared expert                                            |
| ---------------------------------------- | ----------------------------------------------------------- | -------------------------------------------------------- |
| 单卡 MoE                                 | 四个 SwiGLU expert 都在一张卡上，每个 token 选择两个        | 无                                                       |
| 单卡 MoE + shared expert                 | 同样在本卡执行 top-2 路由                                   | 本卡的第五个 expert 处理每个 token                       |
| 双卡 Expert Parallel MoE                 | 每卡两个 SwiGLU expert，经 NCCL all-to-all 分发和收回 token | 无                                                       |
| 双卡 Expert Parallel MoE + shared expert | 同样使用双卡 top-2 路由                                     | 两卡各复制同一份 shared expert，它只处理源 rank 的 token |

使用 shared expert 时，输出是路由 expert 的加权和加上 shared expert 的输出。shared expert 不参与 top-2 选择，也不增加跨卡 payload。范例独立检查每个 token 的 shared 输出，同时检查路由输出和相加后的结果。

双卡部分用小型确定性 router logits 构造全本地、混合跨卡、单 rank 无待算 token 和两张卡输入数不同四种情况。PyTorch 用 NCCL all-to-all 交换 split 数、有效 token 和 expert ID，得到结果后再沿相同的段返回。源 rank 依据保留的 token 索引和路由权重合并输出。单卡部分验证混合路由、部分 experts 空闲和较短 token 批次，不创建 NCCL 进程组。四个后端都与同一份单卡 PyTorch 参考对照。

- `eager` 在 PyTorch 中执行本地 experts。
- `torch-tensorrt` 把每个本地 expert 完整编译成 TensorRT engine。编译要求全图覆盖，并检查实际生成了 engine。
- `native` 用 TensorRT 原生矩阵乘、激活和逐元素层搭建本地 expert。此模式还单独调用 `add_moe` 探测本机融合层。如果 SM120 返回架构拒绝，明确记录该诊断。
- `aoti` 用 `torch.export` 导出固定容量的 SwiGLU，并用 AOTInductor 生成 `output/expert-swiglu.pt2`。各 rank 在自己的 GPU 上加载同一份包，以本地 expert 权重作为输入。单卡模式和 shared expert 也复用该包。路由、NCCL 通信和结果合并仍由 PyTorch 执行。

本地 expert 按固定容量编译，通信只传有效 token。日志中的远端 payload 包含 token、expert ID 和返回结果，split 长度交换另计。统一 runner 需要匹配当前 PyTorch 的 Torch-TensorRT 安装。

单独运行 AOTInductor 打包和推理，随后可在新进程中加载同一份包。

```bash
python3 main.py --backend aoti
python3 main.py --backend aoti --aoti-load-only
```

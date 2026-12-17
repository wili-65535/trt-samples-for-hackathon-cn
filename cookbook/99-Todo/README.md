# 99-Todo

+ cookbook 的待办清单与调研笔记。
+ [外部仓库导入结果](ExternalRepos.md)。

### 1.1 RefitObserver 的 C++ SDK 路径

[RefitObserver](../03-Feature/RefitObserver/README.md) 已演示 C++ API。当前 Makefile 和测试仍指定
`TRT_OBSERVER_PATH` 及对应动态库。后续确认基础环境提供可编译、可链接的 C++ SDK 后，再清理固定外部路径。

## 2. 值得携带的发现

### 2.1 测量的教训

**热降频。** 这台机器上的 GPU 0/1 在持续负载下会到 88-91 °C，并从约 1900 MHz 掉到 **352 MHz**
（`clocks_throttle_reasons.active = 0x20`，软件热降频，功耗 437 W 而上限是 1000 W）。同一个 engine
在凉的 GPU 上测出 2.8 ms，在热的上测出 11.0 ms；有一次扫描**报出 111.8 ms 而正确答案是 10.9 ms**，
还把一个看似的交叉点挪动了一倍。`08-Advance/ContextParallelism` 现在会挑最凉的 GPU、等它们凉下来，
并在每个延迟旁边打印 SM 时钟。**这台机器上任何背靠背取得的延迟数字，如果没有同时记录时钟，都值得怀疑。**

**编排开销淹没被测量。** `08-Advance/MultiTask` 和
`20-PyTorch/Torch-TensorRT/DistributedInference` 一开始都把并发测成了**退步**（0.35x、0.65x、
0.79x），因为每次迭代两道 Python 屏障的开销比被计时的 GPU 工作还大。修法是把工作量放大，并改测吞吐
（屏障只付一次）而不是每轮延迟。`MultiTask` 现在显式测量屏障的地板值并打印在每个结果旁边。
**当每次迭代的工作量逼近它周围同步的开销时，这个基准测试就不再是关于 TensorRT 的了。**

**被探针选择做局的对比。** `04-Feature/OnnxPTQMethod` 曾经只在「离群点被**种进去**的那份数据」上比较
entropy 与 max 校准 —— 在那种数据上 `max` 按构造必赢。加上一个普通探针之后**排名反转了**。另外，
`04-Feature/LowBitQuantization` 曾经在数据显示相反结论的情况下断言「块缩放胜过位数」。
**只要一个对比能被输入的选择做局，就要把它的两面都测。**

还有一个小一点的：`08-Advance/ResourceProbe` 曾经断言它当时恰好观察到的那个具体的析构症状。那个症状是
非确定性的（要么以 0 退出但记录 5 条错误，要么静默 SIGSEGV），所以断言是不稳定的。**断言不变量，不要
断言观察到的现象。**

### 2.2 历史兼容性记录

E8M0 block scale 曾在 2×2 的隔离模型上导致构建失败。同一模型的普通 Q/DQ 能正常构建，当时 FP4 block Q/DQ 也被拒绝。实测入口见 [QDQStructure](../02-API/Layer/QDQStructure/main.py)。

### 2.3 静默失败 —— 这一轮最有价值的产出

这些没有一个会抛异常。每一个都会给出一个看似合理的数字和一个错误的答案。

+ **`refit_module_weights` 接受结构不同的模型。** 用一个 8 层的模块去 refit 一个 6 层的 engine 是
  **被接受的**；之后这个 engine 与该模块的**前 6 层完全一致**（差值 0.0），与它真正的输出则毫无关系。
  多出来的层被一声不吭地丢掉。这是本页最危险的一条 —— `20-PyTorch/Torch-TensorRT/Refit`。
+ **`use_explicit_typing=True` 与 `enabled_precisions=...` 同时出现会被静默接受**，而不是被拒绝。
  我预测会报错，预测错了 —— `06-Workflow/ModelOptimizer`。
+ **给 shape tensor 绑一个设备指针是 SIGSEGV，不是报错。** shape tensor 在主机侧读取，而没有任何地方
  检查这个指针 —— `02-API/ShapeTensor`（该用例在子进程里跑，正是因为它会杀掉进程）。
+ **`MAX` / `MIN` 归约会静默丢掉 NaN**，而 NumPy 会传播它（8.0 / 5.0 对 `nan`），所以 max 归约
  **不是**一个 NaN 检测器 —— `04-Feature/CornerCase`。
+ **TensorRT 可以记录 5 条析构错误却仍然 `exit 0`**，当它的 CUDA 上下文先被销毁时 —— 对任何基于退出码
  的检查都不可见。而且症状是非确定性的：有时是带错误的 exit 0，有时是静默 SIGSEGV ——
  `08-Advance/ResourceProbe`。
+ **相同的权重在 plan 里会被去重**，把一个 18 MiB 的 engine 压成 2 MiB，于是任何建立在「重复权重」之上
  的加载/流式测量都失去意义 —— `08-Advance/MultiDevice`。
+ **`polygraphy run --trt --fp16` 在 `POLYGRAPHY_USE_TENSORRT_RTX=1` 下会丢掉该标志并通过。**
  同样的请求走 `CreateConfig(fp16=True)` 则会抛异常。只看退出码的检查分不出「标志被丢掉」和「标志被
  执行」—— `07-Tool/Polygraphy/TensorRTRTX`。
+ **TF32 默认开启，是手工搭建的网络「对不上」时的头号嫌疑人。** 它在一个正确的网络和 torch 之间制造了
  2.643e-04 的差距，而 float32 下是 8.941e-08，**2956 倍**的差异，读起来和一个转置错的权重块一模一样
  —— `02-API/Network`、`03-Feature/RefitObserver`。
+ **`trt.Weights` 包的是一个指针。** 值是在 `build()` 时读的，不是在 `add_*()` 时。在这中间改动数组会
  静默改变 engine；让它被回收则是一次没有任何提示的 use-after-free —— `02-API/Network/weight_transport.py`。
+ **TensorRT-RTX 的 `set_compute_capability` 在 `num_compute_capabilities` 未赋值时返回 `False` 而不是
  抛异常**，随后构建会悄悄以当前设备为目标 —— `11-TensorRT-RTX/08-DeployTimeRuntimeConfig`。
+ **`IRuntimeConfig` 不会让它的 runtime cache 保活。** 在 `set_runtime_cache()` 之后丢掉最后一个 Python
  引用，进程会段错误，静默地 —— 同一个例子。
+ **两种误差模式可以有相同的 max-abs-diff**，而其中一个是 80/80 个元素都错、另一个只错 1/80。单一的
  标量容差分不出它们 —— `07-Tool/Polygraphy/DebugWorkflow`、`07-Tool/AccuracyCheck`。

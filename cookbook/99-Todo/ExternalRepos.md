# 外部仓库导入结果

汇总 25 个外部 checkout 的最终处理结果，更新于 2026-12-17。R01–R81 各对应一项评审结论，待审区已清空。实测以链接中的环境为准，最近三批在 RTX PRO 5000、TensorRT 11.3.0.99 上验证。

## 最终结果总表

编号沿用各项目原记录。对应同一范例的编号列在同一行，ChatGLM 和 EP-ABI 的 C 编号以项目名前缀区分。来源列注明上游仓库、开发文档或本地验证依据。

| 编号 | 范例或主题 | 来源 | 状态 | 正式入口或日志 | 最终结果 |
| --- | --- | --- | --- | --- | --- |
| R01 | Torch-TensorRT 分区 dry run | [Torch-TensorRT](https://github.com/pytorch/TensorRT/blob/d90bbc7fdb7ba549b002e62658d11591c332bfdc/docsrc/tutorials/compilation_analysis/dryrun.rst) | 已吸收 | [PartitionDryRun](../20-PyTorch/Torch-TensorRT/PartitionDryRun/README.md) | 预报分区数与实际构建一致，输出与 eager 一致。 |
| R02 | LLM 请求计时报表 | [TensorRT-Edge-LLM](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/e2ade51cba92cbecfa79ed01d6633a295ee3e53f/scripts/benchmark_runner/metrics.py) | 已移除 | — | 合成 JSONL 校验通过。 |
| R03 | 低比特权重反量化布局 | [Model Optimizer](https://github.com/NVIDIA/Model-Optimizer/blob/d51201bb7cd3055a04487778e509e568115c2729/modelopt/onnx/graph_surgery/dq_transpose.py) | 已吸收 | [DequantizeLayout](../05-Tool/OnnxWeightProcess/DequantizeLayout/README.md) | 验证权重、量化轴和输出等价，两份图均通过 TensorRT 推理。 |
| R04 | 原生 plan 复用 | [TensorRT-RTX](https://github.com/NVIDIA/TensorRT-RTX/blob/cbffacf00c7d681bb31793e5413463e836af10d3/demo/utils/engine_metadata.py) | 已吸收 | [PlanReuse](../07-Advance/PlanReuse/README.md) | 验证缓存命中，以及权重、profile 或校验和变化后的失效。 |
| R05、EP-ABI A2、A3 | Dilated pooling 等价改写 | [TensorRT-RTX-EP-ABI](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/blob/19b2293ac03fccc1396ae6025651bce18e121d56/src/pooling_dilation_compatibility.h) | 不纳入 | — | 改写后 TensorRT 与 ONNX Runtime 输出一致。Clip、逻辑输出及兼容性改写边界均随该项评审，未纳入独立范例。 |
| R06 | ONNX 与直接建网对照 | [TensorRT-Edge-LLM](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/e2ade51cba92cbecfa79ed01d6633a295ee3e53f/docs/source/developer_guide/software-design/onnxless-builder.md) | 不纳入 | — | 两档输入形状均与 eager 一致。 |
| R07 | 插件动态形状约定 | [TensorRT-Model-Connect](https://github.com/NVIDIA/TensorRT-Model-Connect/blob/d976610ebbb4c41783c73aaf05330fd6eb49a430/core/runtime/tests/test_byok_shape_spec.cpp) | 已吸收 | [QuickDeployablePlugin](../04-Plugin/QuickDeployablePlugin/README.md) | 验证来自两个输入的 shape expression，以及 PushLeft 的运行时 size tensor。 |
| R08 | Torch-TensorRT AOTI 包 | [Torch-TensorRT](https://github.com/pytorch/TensorRT/tree/d90bbc7fdb7ba549b002e62658d11591c332bfdc/examples/torchtrt_aoti_example) | 已吸收 | [GraphBreak](../20-PyTorch/Torch-TensorRT/GraphBreak/README.md) | Python 新进程与独立 C++ 程序均能加载同一个混合执行包。 |
| R09 | StableHLO → MLIR-TensorRT → executor | [TensorRT-Incubator](https://github.com/NVIDIA/TensorRT-Incubator/blob/e5b2b59572155f4259cf8bc8a9d220600f054949/mlir-tensorrt/README.md) | 待兼容版本 | — | TensorRT 11.3 环境下的编译与执行尚未验证。 |
| R10 | Torch-TensorRT 多 profile | [Torch-TensorRT](https://github.com/pytorch/TensorRT/blob/d90bbc7fdb7ba549b002e62658d11591c332bfdc/docsrc/tutorials/runtime_opt/multi_optimization_profiles.rst) | 已吸收 | [SaveLoad](../20-PyTorch/Torch-TensorRT/SaveLoad/README.md) | 在同一个已编译模块中切换两档 batch profile。 |
| R11 | Torch-TensorRT 文件映射权重构建 | [Torch-TensorRT](https://github.com/pytorch/TensorRT/blob/d90bbc7fdb7ba549b002e62658d11591c332bfdc/examples/dynamo/compile_from_mapped_weights.py) | 待接口 | — | 按分区映射权重构建尚未验证。[MMAP](../07-Advance/MMAP/README.md) 覆盖 NumPy 加载和 CUDA 上传。 |
| R12 | Torch-TensorRT 输出预分配 | [Torch-TensorRT](https://github.com/pytorch/TensorRT/blob/d90bbc7fdb7ba549b002e62658d11591c332bfdc/examples/dynamo/pre_allocated_output_example.py) | 不纳入 | — | 指针、输出形状和数值校验通过。 |
| R13 | Torch-TensorRT 数据依赖输出 | [Torch-TensorRT](https://github.com/pytorch/TensorRT/blob/d90bbc7fdb7ba549b002e62658d11591c332bfdc/docsrc/tutorials/runtime_opt/cuda_graphs.rst) | 已吸收 | [DataDependentCompute](../20-PyTorch/Torch-TensorRT/DataDependentCompute/README.md) | 验证 NonZero 的输出分配，以及正常输出和空输出。 |
| R14 | Torch-TensorRT 构建内存预算 | [Torch-TensorRT](https://github.com/pytorch/TensorRT/blob/d90bbc7fdb7ba549b002e62658d11591c332bfdc/examples/dynamo/low_cpu_memory_compilation.py) | 已吸收 | [SaveLoad](../20-PyTorch/Torch-TensorRT/SaveLoad/README.md) | 验证 CPU 内存预算触发多 engine 分区。 |
| R15、EP-ABI C1 | CUPTI 统计 HtoD | [TensorRT-RTX-EP-ABI](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/blob/19b2293ac03fccc1396ae6025651bce18e121d56/tests/test_tensorrt_rtx_zero_copy_cupti.cpp) | 已吸收 | [CuptiMemcpyCount](../07-Advance/CuptiMemcpyCount/README.md) | 原生 C++ 推理的显式上传和 GPU 常驻路径分别记录 1 次和 0 次 HtoD。 |
| R16、ChatGLM C10 | 原生 TensorRT prefill 与 decode | ChatGLM-6B（本地 checkout） | 已吸收 | [Decoder](../07-Advance/Decoder/README.md) | 同一 engine 切换 profile，logits 与 K/V 通过 eager 和 ONNX Runtime 校验。 |
| R17 | 跨请求复用 KV 前缀 | [TensorRT-Edge-LLM](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/e2ade51cba92cbecfa79ed01d6633a295ee3e53f/docs/source/user_guide/features/kv-cache-reuse.md) | 已吸收 | [Decoder](../07-Advance/Decoder/README.md) | 验证前缀命中和并行请求的独立续写。 |
| R18 | Cross-attention K/V 预计算 | [Model Optimizer](https://github.com/NVIDIA/Model-Optimizer/blob/d51201bb7cd3055a04487778e509e568115c2729/modelopt/onnx/graph_surgery/encoder_cross_kv.py) | 不纳入 | — | 两档 source 长度与多个 decode 步校验通过。 |
| R19 | Torch-TensorRT 多输入共享动态维 | [Torch-TensorRT](https://github.com/pytorch/TensorRT/blob/d90bbc7fdb7ba549b002e62658d11591c332bfdc/examples/dynamo/shared_dynamic_dims_example.py) | 已吸收 | [SaveLoad](../20-PyTorch/Torch-TensorRT/SaveLoad/README.md) | 两个输入共享 batch 符号，两档 batch 均通过。 |
| R20 | Torch-TensorRT 分区调试信息 | [Torch-TensorRT](https://github.com/pytorch/TensorRT/blob/d90bbc7fdb7ba549b002e62658d11591c332bfdc/examples/dynamo/debugger_example.py) | 已吸收 | [GraphBreak](../20-PyTorch/Torch-TensorRT/GraphBreak/README.md) | 生成编译前后 FX 图及 engine layer-info JSON。 |
| R21 | 动态形状的 context 激活显存 | [TensorRT-RTX](https://github.com/NVIDIA/TensorRT-RTX/tree/cbffacf00c7d681bb31793e5413463e836af10d3/samples/memoryManagement) | 不纳入 | — | 已测不同形状的分配量并校验输出。 |
| R22 | 推理缓冲区与跨流流水线 | [TensorRT SDK：IExecutionContext](https://docs.nvidia.com/deeplearning/tensorrt/latest/_static/python-api/infer/Core/ExecutionContext.html) | 已吸收 | [Pipeline](../07-Advance/Pipeline/README.md) | 原生 TensorRT 三流、双缓冲的 12 份输出校验通过。 |
| R23 | GQA 的两种 ONNX 表示 | [Model Optimizer](https://github.com/NVIDIA/Model-Optimizer/blob/d51201bb7cd3055a04487778e509e568115c2729/modelopt/onnx/graph_surgery/gqa_replacement.py) | 已吸收 | [OnnxOperator](../07-Advance/OnnxOperator/README.md) | 标准 ONNX 与 ORT contrib 导出均通过 ONNX checker。 |
| R24 | 投机解码与 KV 回退 | [TensorRT-LLM：投机解码](https://nvidia.github.io/TensorRT-LLM/advanced/speculative-decoding.html) | 已吸收 | [Decoder](../07-Advance/Decoder/README.md) | 全接受、部分接受和首个拒绝均与逐 token greedy 一致。 |
| R25 | 连续批处理 | [TensorRT-Edge-LLM：in-flight batching](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/features/in-flight-batching.html) | 已吸收 | [ContinuousBatching](../10-TensorRT-LLM/ContinuousBatching/README.md) | 验证请求加入、退出及 KV 槽位复用。 |
| R26 | Packed variable-length attention | [Torch-TensorRT](https://github.com/pytorch/TensorRT/blob/d90bbc7fdb7ba549b002e62658d11591c332bfdc/examples/dynamo/packed_varlen_attention.py) | 不纳入 | — | PyTorch 数值和分段隔离通过；TensorRT engine 未验证。 |
| R27 | Optimization profile 切换成本 | [TensorRT SDK：profile 切换](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html#overhead-of-shape-change-and-optimization-profile-switching) | 已吸收 | [MultiContext](../07-Advance/MultiContext/README.md) | 对照切换后的首次 enqueue 和重复执行。 |
| R28 | Torch-TensorRT 分层分区 | [Torch-TensorRT：分区机制](https://docs.pytorch.org/TensorRT/contributors/partitioning.html) | 已吸收 | [HierarchicalPartitioning](../20-PyTorch/Torch-TensorRT/HierarchicalPartitioning/README.md) | 两段 TensorRT 和一段 Inductor 通过编译及数值验证。 |
| R29 | 原地更新调用方持有的 KV | [Torch-TensorRT](https://github.com/pytorch/TensorRT/blob/d90bbc7fdb7ba549b002e62658d11591c332bfdc/examples/dynamo/aliased_io_user_inputs.py) | 不纳入 | — | 两个 engine 均报告 KV 更新的 aliased I/O。 |
| R30 | 约束解码与 KV catch-up | [TensorRT-Edge-LLM：guided decoding](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/features/guided-decoding.html) | 已吸收 | [Decoder](../07-Advance/Decoder/README.md) | 逐 token 与批量补齐产生相同 JSON、logits 和 KV。 |
| R31 | FP8 KV cache | [TensorRT-Edge-LLM](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/e2ade51cba92cbecfa79ed01d6633a295ee3e53f/docs/source/user_guide/features/FP8KV.md) | 不纳入 | — | E4M3 将 K/V 存储从 4,096 B 降至 2,048 B，top-1 一致 6/6。 |
| R32 | Torch-TensorRT 导出原生 plan 的命名 I/O | [Torch-TensorRT](https://github.com/pytorch/TensorRT/blob/d90bbc7fdb7ba549b002e62658d11591c332bfdc/examples/dynamo/engine_converter_binding_names.py) | 已吸收 | [SaveLoad](../20-PyTorch/Torch-TensorRT/SaveLoad/README.md#多输入多输出) | 验证嵌套输入、字典输出的 TensorRT 绑定和数值。 |
| R33 | 异步设备权重 refit | [TensorRT SDK：IRefitter](https://docs.nvidia.com/deeplearning/tensorrt/11.4.0/_static/c-api/classnvinfer1_1_1_i_refitter.html) | 已吸收 | [Refit](../03-Feature/Refit/README.md#异步设备权重) | 同流和跨流 refit 均通过，验证 GPU 权重缓冲复用。 |
| R34 | ORT CUDA EP 与 TensorRT 串联 | [ONNX Runtime：CUDA EP](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) | 已吸收 | [OnnxruntimeTensorRTSeries](../07-Advance/OnnxruntimeTensorRTSeries/README.md) | 共用 CUDA stream 和设备缓冲，设备常驻路径无 HtoD/DtoH。 |
| R35 | 分页 KV 尾页写时复制 | [TensorRT-Edge-LLM](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/e2ade51cba92cbecfa79ed01d6633a295ee3e53f/docs/source/user_guide/features/kv-cache-reuse.md) | 不纳入 | — | 满页共享、尾页复制与释放复用通过数值校验。 |
| R36 | 视觉 token 裁剪的 prefill | [TensorRT-Edge-LLM：视觉 token 裁剪](https://nvidia.github.io/TensorRT-Edge-LLM/0.12.0/user_guide/features/visual-token-pruning.html) | 不纳入 | — | 三档固定长度 profile 通过。 |
| R37 | Skip-softmax attention | [TensorRT-Edge-LLM](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/e2ade51cba92cbecfa79ed01d6633a295ee3e53f/docs/source/user_guide/features/skip-softmax.md) | 不纳入 | — | 本地 Triton 对照验证了两个阈值。 |
| R38 | GPU 常驻 LoRA adapter 切换 | [TensorRT-LLM：LoRA runtime](https://nvidia.github.io/TensorRT-LLM/latest/cpp_api/runtime/loraManager.html) | 不纳入 | — | A/B/禁用三路数值一致，切换窗口无主机拷贝。 |
| R39 | 更新 CUDA Graph 的请求地址 | [CUDA 编程指南：CUDA Graph Update](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#updating-instantiated-graphs) | 已吸收 | [CudaGraph-2](../07-Advance/CudaGraph-2/README.md) | 同一个 graph executable 更新两个拷贝节点，三组请求回放通过。 |
| R40 | 分块 prefill 与 decode 交错 | [TensorRT-LLM：chunked context](https://nvidia.github.io/TensorRT-LLM/1.2.0rc5/features/paged-attention-ifb-scheduler.html#chunked-context-a-k-a-chunked-prefill) | 不纳入 | — | 长 prefill 与短 decode 的交错输出和 KV 校验通过。 |
| R41 | ONNX parser 支持检查驱动的混合执行 | [TensorRT SDK：ONNX parser](https://docs.nvidia.com/deeplearning/tensorrt/latest/_static/python-api/parsers/Onnx/pyOnnx.html)；ONNX Runtime CUDA EP | 不纳入 | — | 两段 TensorRT 与 ORT CUDA EP FastGelu 串联校验通过。 |
| R42 | FP8 embedding 按行反量化 | [TensorRT-Edge-LLM：FP8 Embedding](https://nvidia.github.io/TensorRT-Edge-LLM/0.12.0/user_guide/features/fp8-embedding.html) | 不纳入 | — | 按字节选行再反量化通过重复和乱序索引校验。 |
| R43 | 按请求种子采样 | [TensorRT-Edge-LLM：请求输入格式](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/main/docs/source/user_guide/format/input-format.md)；[TensorRT-LLM：采样](https://nvidia.github.io/TensorRT-LLM/latest/features/sampling.html) | 不纳入 | — | 批次重排和 slot 复用时，请求的 token 序列一致。 |
| R44 | 按模块路径指定 Torch-TensorRT region | [Torch-TensorRT：region](https://docs.pytorch.org/TensorRT/py_api/region.html) | 不纳入 | — | 当前环境未验证 region 编译。 |
| R45 | 双 engine 热切换 | [Triton Inference Server：模型管理](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_management.html) | 不纳入 | — | 热切换、失败回退和旧请求排空通过。 |
| R46 | 双 engine 的物理 I/O 格式 | [TensorRT SDK：I/O 格式](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/data-format-desc.html) | 不纳入 | — | 直接共享和重排路径均通过数值校验。 |
| R47 | 流式音频状态、尾块和重置 | [TensorRT-Model-Connect](https://github.com/NVIDIA/TensorRT-Model-Connect/tree/d976610ebbb4c41783c73aaf05330fd6eb49a430/examples/audio_streaming) | 不纳入 | — | 交错请求、单样本尾块和状态重置通过。 |
| R48 | 分页 KV 主存卸载与预取 | [TensorRT-LLM：KV cache](https://nvidia.github.io/TensorRT-LLM/latest/features/kvcache.html) | 不纳入 | — | 两个 GPU slot 的页恢复与 attention 结果通过。 |
| R49、EP-ABI B4 | RTX EPContext 编译与重载 | [TensorRT-RTX-EP-ABI](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/tree/19b2293ac03fccc1396ae6025651bce18e121d56/examples/cxx/40_ep-context) | 已吸收 | [09-EPContext](../11-TensorRT-RTX/09-EPContext/README.md) | 内嵌和外置编译产物均在新进程重载并通过数值校验。C++ EPContext 待相应 SDK。 |
| R50 | 分片 TimingCache 合并 | [TensorRT SDK：ITimingCache](https://docs.nvidia.com/deeplearning/tensorrt/latest/_static/c-api/classnvinfer1_1_1_i_timing_cache.html) | 已吸收 | [TimingCache](../03-Feature/TimingCache/README.md) | 合并后两份 plan 均通过重建和推理，重建无新增缓存键。 |
| R51 | 插件实例共享 GPU 权重 | [TensorRT SDK：IPluginResource](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/plugins-advanced.html) | 已吸收 | [Resource-2](../04-Plugin/Resource-2/README.md) | 三个 context 复用两份设备权重，最后一个引用释放后回收。 |
| R52 | ONNX 外置权重打包与迁移 | [ONNX 规范：External Data](https://onnx.ai/onnx/repo-docs/ExternalData.html) | 不纳入 | — | 迁移后构建和推理成功，验证缺失权重文件的诊断。 |
| R53 | 数据依赖输出交给下游 engine | 本地范例，延伸 [TensorRT OutputAllocator](../03-Feature/OutputAllocator/README.md) | 不纳入 | — | 五组请求一致，固定容量路线免去为设置 shape 的五次回读。 |
| R54 | DLPack 非默认流交接 | [Array API 规范：DLPack](https://data-apis.org/array-api/latest/design_topics/data_interchange.html) | 已吸收 | [DLPackStreamHandoff](../07-Advance/DLPackStreamHandoff/README.md) | PyTorch、CuPy 和 TensorRT 端到端校验通过，两次交换复用设备指针。 |
| R55 | CUDA 跨进程共享设备内存 | [CUDA 编程指南：IPC](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/inter-process-communication.html) | 已吸收 | [CudaIPC](../07-Advance/CudaIPC/README.md) | 子进程通过 CUDA IPC 执行设备内复制，父进程逐字节验证。 |
| R56 | CUDA 内存池按流释放 | [CUDA 编程指南：流有序内存分配](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html) | 已吸收 | [CudaMemoryPool](../07-Advance/CudaMemoryPool/README.md) | 两类内存池各通过六次跨流回读，归还后使用量归零。 |
| R57 | Beam search KV 重排与父分支共享 | [TensorRT-LLM：beam search](https://nvidia.github.io/TensorRT-LLM/features/beam-search-shared-prefix-attention.html) | 不纳入 | — | 重复父分支、EOS 和顺序重排均通过。 |
| R58 | 滑动窗口的环形 KV | [TensorRT-LLM：长序列](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/long-sequence.md) | 不纳入 | — | 14 步输出通过，覆盖三次绕回。 |
| R59 | 前缀 KV 身份与失效 | [TensorRT-LLM：KV Cache System](https://nvidia.github.io/TensorRT-LLM/latest/features/kvcache.html) | 不纳入 | — | 四类身份变更触发未命中，版本退役不影响新版本。 |
| R60 | 两个 TensorRT engine 传输缓冲区 | [TensorRT-LLM：分离式服务](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/disagg-serving.md) | 已吸收 | [MultiDevice](../07-Advance/MultiDevice/README.md#buffertransfer) | 单卡 DtoD、双卡 P2P 和两种配置下的锁页主存中转均通过。 |
| R61 | 大图语义分割分块与拼接 | 本地范例，延伸 [C++ 语义分割](../06-Workflow/SemanticSegmentation-C++/README.md) | 不纳入 | — | 9 块结果拼接后与整图 logits 和标签一致。 |
| R62 | 批量检测 NMS | 本地检测后处理验证，未找到具体上游范例记录 | 不纳入 | — | 空图、逐图计数以及按类和类别无关的语义均通过。 |
| R63 | 流式 CTC greedy 跨块状态 | 本地范例，延伸 R47 的流式状态验证 | 不纳入 | — | 交错请求的逐块结果、整段参考和重置均通过。 |
| R64 | 扩散推理 CFG 合批 | [Diffusers：Stable Diffusion pipeline](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py) | 不纳入 | — | 合批与分跑的六步 latent 一致。 |
| R65 | 双卡 SwiGLU MLP | [TensorRT OSS：Polygraphy 多卡分片](https://github.com/NVIDIA/TensorRT/tree/2547f7a85016b6c42ce4e02d6a844652f16ef891/tools/Polygraphy/examples/cli/multi_device) | 已吸收 | [MultiDevice](../07-Advance/MultiDevice/README.md) | 权重分片和 NCCL AllReduce 输出与单卡完整 MLP 一致。 |
| R66 | 双卡流水线微批 | 本地范例，延伸 [Pipeline](../07-Advance/Pipeline/README.md)（R22） | 不纳入 | — | P2P 和锁页主存均通过单 slot、双 slot 的顺序与数值验证。 |
| R67 | 词表分片 Top-K | 本地双卡 Top-K 验证，未找到具体上游范例记录 | 不纳入 | — | 三档 K 的归并 ID 与分数均与完整投影一致。 |
| R68 | 双卡 Prefill/Decode 请求队列 | 本地范例，延伸 R60 的 TensorRT-LLM 分离式服务 | 已吸收 | [PrefillDecodeQueue](../10-TensorRT-LLM/PrefillDecodeQueue/README.md) | P2P 和锁页主存均通过 7 请求、28 token、背压及页序验证。 |
| R69 | 单卡及双卡 MoE | 本地 MoE 验证，使用 PyTorch/NCCL 与 TensorRT | 已吸收 | [MoE](../07-Advance/MoE/README.md) | 有无 shared expert 的四种组合在四个后端通过。SM120 融合 IMoELayer 待支持。 |
| R70 | 双卡 collective 的 CUDA Graph | 本地范例，延伸 R65 的双卡 collective | 已吸收 | [MultiDevice](../07-Advance/MultiDevice/README.md) | 两卡捕获 AllReduce 后，三组输入回放与普通 enqueue 一致。 |
| R71 | C++ 文件流 plan reader | TensorRT SDK：IStreamReaderV2（本地验证） | 不纳入 | — | 主机与设备 read 回调、64 KiB staging 和截断验证通过。 |
| R72 | 流式精度保存与回放 | TensorRT OSS：Polygraphy 精度调试（本地验证） | 不纳入 | — | 八组独立 TensorRT 回放及精度偏差检测通过。 |
| R73 | 嵌套 ONNX 函数的 parser 诊断 | TensorRT SDK：ONNX parser（本地验证） | 不纳入 | — | 诊断定位到嵌套函数的叶节点。 |
| R74 | ONNX 低精度常量字节 | [TensorRT OSS：ONNX GraphSurgeon](https://github.com/NVIDIA/TensorRT/tree/2547f7a85016b6c42ce4e02d6a844652f16ef891/tools/onnx-graphsurgeon/examples/12_using_numpy_unsupported_dtypes) | 已吸收 | [OnnxFP8QDQConvert](../05-Tool/OnnxFP8QDQConvert/README.md#保留低精度常量字节) | 单独脚本验证 BF16、FP8 字节往返及 TensorRT、ONNX Runtime 和 NumPy 数值一致。 |
| R75 | 独立 checkpoint 的 refit | [TensorRT-RTX-EP-ABI](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/blob/19b2293ac03fccc1396ae6025651bce18e121d56/src/weightless_refit.h) | 已吸收 | [Refit](../03-Feature/Refit/README.md#独立权重文件) | 同一 stripped plan 在两个新进程中恢复不同权重，错名 checkpoint 被拒绝。 |
| R76 | CUDA 内存池分配 context scratch | TensorRT SDK 和 CUDA 内存池（本地验证）；关联 EP-ABI B2 | 不纳入 | — | 两个 context 独立分配并归还，trim 后使用量归零。 |
| R77 | Polygraphy 插件替换调优 | [TensorRT OSS：Polygraphy](https://github.com/NVIDIA/TensorRT/tree/2547f7a85016b6c42ce4e02d6a844652f16ef891/tools/Polygraphy/examples/cli/plugin_autotuner/01_cli_demo) | 已吸收 | [Autotune](../05-Tool/Polygraphy/Autotune/README.md) | 强制替换和最终图均通过数值校验，本次实测选择原图。直接使用 Polygraphy autotune 待兼容。 |
| R78 | 为数据依赖 Range 设上界 | TensorRT OSS：Polygraphy 的 Range 上界处理 | 不纳入 | — | 界内结果保持原长度，超界输入截为 32。 |
| R79 | 限时动态批处理 | [tensorrt-laboratory](https://github.com/NVIDIA/tensorrt-laboratory/tree/33b6fdf2935cd49944ae7d16601cc58f6199cd49/examples/03_Batching) | 已吸收 | [Decoder-DeadlineBatching](../07-Advance/Decoder-DeadlineBatching/README.md) | 12 个请求分成 4 批，最大模拟等待 3 ms，逐请求结果一致。 |
| R80 | NumPy 普通加载与只读 mmap | [Torch-TensorRT（原型灵感）](https://github.com/pytorch/TensorRT/blob/d90bbc7fdb7ba549b002e62658d11591c332bfdc/examples/dynamo/compile_from_mapped_weights.py)；当前例使用 NumPy 与 CUDA | 已吸收 | [MMAP](../07-Advance/MMAP/README.md) | 两种方式均上传同一个 16 MiB 数组，GPU 回读一致。 |
| R81、EP-ABI B3 | Weightless RTX EPContext | [TensorRT-RTX-EP-ABI](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/blob/19b2293ac03fccc1396ae6025651bce18e121d56/src/weightless_refit.h) | 已吸收 | [09-EPContext](../11-TensorRT-RTX/09-EPContext/README.md) | 原始 ONNX 移出后仍可加载，用独立进程验证 refit 和推理。C++ 外置 initializer offset 复用待相应 SDK。 |
| ChatGLM C1 | K/V 打包为单个输入和输出 | ChatGLM-6B（本地 ChatGLM6B-GitLab） | 已吸收 | [GPT-2 KV cache](../06-Workflow/PyTorch-KVCache-ONNX-TensorRT/README.md) | 验证打包后的 cache I/O。 |
| ChatGLM C2 | Past/present 共享设备缓冲区 | ChatGLM-6B（本地 ChatGLM6B-GitLab） | 已吸收 | [GPT-2 KV cache](../06-Workflow/PyTorch-KVCache-ONNX-TensorRT/README.md) | 以序列优先布局验证输入和输出共享同一设备分配。 |
| ChatGLM C3 | Engine 返回 token ID | ChatGLM-6B（本地 ChatGLM6B-GitLab） | 已吸收 | [GPT-2 KV cache](../06-Workflow/PyTorch-KVCache-ONNX-TensorRT/README.md) | 对照 engine 返回 token ID 与返回 logits。 |
| ChatGLM C4 | 带真实 KV 输入的 ONNX 导出 | ChatGLM-6B（本地 ChatGLM6B-GitLab） | 已覆盖 | [GPT-2 KV cache](../06-Workflow/PyTorch-KVCache-ONNX-TensorRT/README.md) | Wrapper 验证不同 cache 长度。旧的模型内补丁不纳入。 |
| ChatGLM C5 | 标记 ONNX 中间输出 | ChatGLM-6B（本地 ChatGLM6B-GitLab） | 已吸收 | [GraphSurgeon 中间输出定位](../05-Tool/OnnxGraphSurgeon/11_mark_output_to_bisect.py) | 定位首个出现数值偏离的节点。 |
| ChatGLM C6 | 预计算 rotary 常量表 | ChatGLM-6B（本地 ChatGLM6B-GitLab） | 已吸收 | [GraphSurgeon 常量表](../05-Tool/OnnxGraphSurgeon/12_constant_table.py) | 以主机侧脚本生成有界常量表。 |
| ChatGLM C7 | Attention 布局的 Transpose 重排 | ChatGLM-6B（本地 ChatGLM6B-GitLab） | 按需复查 | — | 保留为有可复现布局或融合缺口时的备选。 |
| ChatGLM C8 | 从另一份 ONNX 引入输出头 | ChatGLM-6B（本地 ChatGLM6B-GitLab） | 已吸收 | [GraphSurgeon 合并模型](../05-Tool/OnnxGraphSurgeon/13_merge_two_models.py) | 加载输出头权重并折为常量或移植节点。 |
| ChatGLM C9 | 连续数组构造 ONNX 常量 | ChatGLM-6B（本地 ChatGLM6B-GitLab） | 已覆盖 | [GraphSurgeon 常量表](../05-Tool/OnnxGraphSurgeon/12_constant_table.py) | 显式使用连续数组构造常量。 |
| ChatGLM C11 | 分阶段构建和产物复用 | ChatGLM-6B（本地 ChatGLM6B-GitLab） | 已覆盖 | [GPT-2 KV cache](../06-Workflow/PyTorch-KVCache-ONNX-TensorRT/README.md) | 保留产物复用，原模型配置和 Makefile 不纳入。 |
| ChatGLM C12 | 模型阶段 NVTX 插桩 | ChatGLM-6B（本地 ChatGLM6B-GitLab） | 已覆盖 | [nvtx](../05-Tool/nvtx/README.md) | 通用插桩已覆盖，原模型补丁不纳入。 |
| — | 完整 ChatGLM-6B 部署 | ChatGLM-6B（本地 ChatGLM6B-GitLab） | 不纳入 | — | KV cache 工作流以 GPT-2 small 实测，原始 ChatGLM-6B checkpoint 未运行。 |
| EP-ABI A1 | 按策略做 Q/DQ lowering | [TensorRT-RTX-EP-ABI](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/tree/19b2293ac03fccc1396ae6025651bce18e121d56) | 按需复查 | [Q/DQ 结构](../02-API/Layer/QDQStructure/main.py) | 完整 lowering 不纳入。 |
| EP-ABI B1 | 按形状或配置缓存 CUDA Graph | [TensorRT-RTX-EP-ABI](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/tree/19b2293ac03fccc1396ae6025651bce18e121d56) | 已覆盖 | [CudaGraph](../07-Advance/CudaGraph/README.md) | 按形状捕获与分发已覆盖。 |
| EP-ABI B2 | 自定义 GPU allocator 与 CiG | [TensorRT-RTX-EP-ABI](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/tree/19b2293ac03fccc1396ae6025651bce18e121d56) | 部分覆盖 | [GPUAllocator](../03-Feature/GPUAllocator/README.md) | 已覆盖 allocator 挂接。RTX/CiG 集成待相应平台，并发 scratch 内存池验证见 R76。 |
| EP-ABI C2 | 自动生成 provider 选项文档 | [TensorRT-RTX-EP-ABI](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/tree/19b2293ac03fccc1396ae6025651bce18e121d56) | 按需复查 | — | 未纳入独立工具。 |
| EP-ABI C3 | Provider 文件路径校验 | [TensorRT-RTX-EP-ABI](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/tree/19b2293ac03fccc1396ae6025651bce18e121d56) | 按需复查 | — | 未纳入独立工具。 |
| EP-ABI C4 | C++ ONNX 测试模型构造器 | [TensorRT-RTX-EP-ABI](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/tree/19b2293ac03fccc1396ae6025651bce18e121d56) | 不纳入 | — | 留在上游测试代码。 |
| EP-ABI C5 | Windows DLL 签名校验 | [TensorRT-RTX-EP-ABI](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/tree/19b2293ac03fccc1396ae6025651bce18e121d56) | 不纳入 | — | 留在上游加载流程。 |
| EP-ABI D | Windows 图形互操作、EP ABI 本体和 SDK 工具 | [TensorRT-RTX-EP-ABI](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/tree/19b2293ac03fccc1396ae6025651bce18e121d56) | 不纳入 | — | D3D12/Vulkan、ORT V2 device API 专项演示及 SDK 构建与打包流程留在上游。 |
| M4 | Q/DQ 放置调参 | Model Optimizer | 已吸收 | [QDQPlacementAutotune](../05-Tool/QDQPlacementAutotune/README.md) | 基于实际构建与推理比较 Q/DQ 放置。 |
| M11 | BF16 autocast 与节点敏感性 | Model Optimizer | 已吸收 | [Model Optimizer → ONNX → TensorRT](../06-Workflow/PyTorch-ModelOptimizer-ONNX-TensorRT/README.md) | 已由 autocast 和节点敏感性两个 case 覆盖。 |
| N1、N2 | Builder 构建选项和版本指纹 | TensorRT 11.3 | 已覆盖 | [BuildRoute](../03-Feature/BuildRoute/README.md) | 覆盖构建选项、tuner 版本和选项数。 |
| N3 | FFTPlugin | TensorRT 11.3 | 已覆盖 | [DefaultPlugin](../04-Plugin/DefaultPlugin/README.md) | 已补 FFTPlugin。 |
| N4 | DLA workspace 分配策略 | TensorRT 11.3 | 已记录 | [DLAStandalone](../03-Feature/DLAStandalone/README.md) | 该策略已记录，未增加独立用例。 |
| N5 | trtexec checker blob | TensorRT 11.3 | 已记录 | [trtexec](../05-Tool/trtexec/README.md) | 已记录 dump 和 load checker blob 选项。 |
| N6 | TensorRT 11.3 API 快照 | TensorRT 11.3 | 已覆盖 | [ListAPIs](../05-Tool/ListAPIs/README.md) | 已保存 11.3 API 快照。 |
| — | Builder 流式序列化和导出器子图折叠 | TensorRT OSS | 已覆盖 | [Builder](../02-API/Builder/main.py) · [GraphSurgeon](../05-Tool/OnnxGraphSurgeon/14_fold_exporter_subgraphs.py) | 分别覆盖 plan 流式写出与 ONNX 导出器子图常量折叠。 |
| — | DLA 和 Safety 专属流程 | TensorRT SDK | 待硬件或 SDK | [DLAStandalone](../03-Feature/DLAStandalone/README.md) | 完整专属流程待对应环境。 |
| — | 旧 PTQ 校准和弱类型 | TensorRT OSS | 不纳入 | — | 旧版 API 示例留在上游。 |
| — | Model Optimizer 导出、量化、QAT 和插件 PTQ | Model Optimizer | 已覆盖 | [ModelOpt → Torch-TensorRT](../06-Workflow/ModelOptimizer/README.md) · [ONNX 量化与 QAT](../06-Workflow/PyTorch-ModelOptimizer-ONNX-TensorRT/README.md) · [ONNX 插件 PTQ](../04-Plugin/ONNXPTQWithPlugin/README.md) | 对应场景均有可运行入口。 |
| — | 完整 LLM 训练、量化、剪枝和蒸馏配方 | Model Optimizer | 不纳入 | — | 完整配方留在上游。 |
| — | RTX 客户端部署与 Polygraphy 后端 | TensorRT-RTX | 已覆盖 | [RTX 部署](../11-TensorRT-RTX/README.md) · [Polygraphy RTX 后端](../05-Tool/Polygraphy/TensorRTRTX/README.md) | 覆盖 RTX engine 部署和 Polygraphy 后端选择。 |
| — | RTX FLUX 和 WebUI | TensorRT-RTX | 不纳入 | — | 应用留在上游。 |
| — | 图变换、GPU 遥测和参数化插件 | TensorRT-Model-Connect | 已覆盖 | [GraphTransform](../12-TensorRT-Model-Connect/GraphTransform/README.md) · [GpuTelemetry](../12-TensorRT-Model-Connect/GpuTelemetry/README.md) · [ParameterizedPlugin](../12-TensorRT-Model-Connect/ParameterizedPlugin/README.md) | 三个机制各有范例。 |
| — | 完整 bundle、配方工具和模型家族框架 | TensorRT-Model-Connect | 不纳入 | — | 框架和配方留在上游。 |
| — | 阶段 profiler、连续批处理与双卡 Prefill/Decode | TensorRT-Edge-LLM、TensorRT-LLM | 已覆盖 | [StageProfiler](../13-TensorRT-Edge-LLM/StageProfiler/README.md) · [TensorRT-LLM](../10-TensorRT-LLM/README.md) | 覆盖阶段观测、连续批处理和双卡队列（R25、R68）。 |
| — | KV cache 可视化与专属设备流程 | TensorRT-Edge-LLM、TensorRT-LLM | 待条件 | — | KV 可视化待真实事件生产者，Jetson/DRIVE 专属路径待硬件。 |
| — | 完整模型服务和跨节点调度 | TensorRT-Edge-LLM、TensorRT-LLM | 不纳入 | — | 服务和调度框架留在上游。 |
| — | Torch-TensorRT 部署与普通 AOTI | Torch-TensorRT、PyTorch | 已覆盖 | [Torch-TensorRT](../20-PyTorch/Torch-TensorRT/README.md) · [TorchCompile](../20-PyTorch/TorchCompile/README.md) | 覆盖编译、运行和部署，普通 AOTI 有 Python/C++ 入口。 |
| — | 完整 Torch CLI 和 ExecuTorch | Torch-TensorRT | 不纳入 | — | 部署工具链留在上游。 |
| — | Tripy 张量操作 | TensorRT-Incubator | 已覆盖 | [nvtriPy](../05-Tool/nvtriPy/README.md) | 覆盖基础张量操作，MLIR-TensorRT 编译执行见 R09。 |
| — | 完整编译器构建与大模型 notebook | TensorRT-Incubator | 不纳入 | — | 源码构建和 notebook 留在上游。 |
| — | 扩散模型管理、refit 与构建进度 | Stable-Diffusion-WebUI-TensorRT | 已吸收 | [Refit](../03-Feature/Refit/README.md) · [ProgressMonitor](../03-Feature/ProgressMonitor/README.md) | 通用机制已有入口，旧 WebUI 扩展留在上游。 |
| — | 早期 QAT 导出与后处理 | sampleQAT | 已覆盖 | [Model Optimizer 工作流](../06-Workflow/ModelOptimizer/README.md) | 使用现有量化工作流，旧量化脚本留在上游。 |
| — | TensorFlow 到 TensorRT | tensorflow/tensorrt | 已覆盖 | [TF-TRT](../06-Workflow/TensorFlow-TensorRT/README.md) | 现有工作流覆盖转换，旧 benchmark 框架留在上游。 |
| — | PyTorch 转换器注册 | torch2trt | 已覆盖 | [Torch-TensorRT converter](../20-PyTorch/Torch-TensorRT/ConverterOverloading/README.md) | 转换器注册有对应入口，第二套运行时留在上游。 |
| — | 手工构图与完整模型应用 | tensorrtx | 部分覆盖 | [Network API](../02-API/Network/README.md) | 手工构图已覆盖，完整 YOLO/Qwen 留在上游。 |
| — | 多流与限时批处理 | tensorrt-laboratory | 已覆盖 | [MultiStream](../07-Advance/MultiStream/README.md) · [Decoder-DeadlineBatching](../07-Advance/Decoder-DeadlineBatching/README.md) | 多流和批处理有范例，旧 gRPC 服务留在上游。 |
| — | 检测、医疗与 Jetson 应用 | object-detection-tensorrt-example、healthcare-on-tap-TRT-TRITON-demo、jetson-inference | 相关流程已覆盖 | [Triton 部署](../05-Tool/TritonServerDeploy/README.md) · [C++ 语义分割](../06-Workflow/SemanticSegmentation-C++/README.md) | SSD 摄像头、医疗 notebook、ROS/WebRTC 留在上游。Jetson camera/NVMM 待硬件。 |

## 公开来源快照

| 公开 checkout                            | 已阅提交                                   |
| ---------------------------------------- | ------------------------------------------ |
| `Model-Optimizer-GitHub`                 | `d51201bb7cd3055a04487778e509e568115c2729` |
| `sampleQAT-GitHub`                       | `6623fd42a185437af81eb65e3940172868c57e3d` |
| `Stable-Diffusion-WebUI-TensorRT-GitHub` | `b75f5604a7e4534899c720ef8db5e15042b2b9f9` |
| `TensorRT-Edge-LLM-GitHub`               | `e2ade51cba92cbecfa79ed01d6633a295ee3e53f` |
| `TensorRT-GitHub`                        | `2547f7a85016b6c42ce4e02d6a844652f16ef891` |
| `TensorRT-Incubator-GitHub`              | `e5b2b59572155f4259cf8bc8a9d220600f054949` |
| `tensorrt-laboratory-GitHub`             | `33b6fdf2935cd49944ae7d16601cc58f6199cd49` |
| `TensorRT-LLM-GitHub`                    | `fdc96cd4d5206641bd6b8e122d3c8c8e99aca468` |
| `TensorRT-Model-Connect-GitHub`          | `d976610ebbb4c41783c73aaf05330fd6eb49a430` |
| `TensorRT-RTX-EP-ABI-GitHub`             | `19b2293ac03fccc1396ae6025651bce18e121d56` |
| `TensorRT-RTX-GitHub`                    | `cbffacf00c7d681bb31793e5413463e836af10d3` |
| `tensorrtx-GitHub`                       | `89db56262a761f6ac63544634757cd949b756ee3` |
| `Torch-TensorRT-GitHub`                  | `6df0db3ad23164e7c574584f417c31e0d6b05036` |
| `TorchTensorRT-GitHub`                   | `d90bbc7fdb7ba549b002e62658d11591c332bfdc` |
| `healthcare-on-tap-TRT-TRITON-demo`      | `64e856d5da6694e9d52292a51ea85fc3113ad7e7` |
| `jetson-inference-GitHub`                | `45da40a8f3c180191b269f57f736caaa025b8a69` |
| `object-detection-tensorrt-example`      | `feb3632ed289fb71acb84e28a4f51931fc8c7e13` |
| `TFTRT-GitHub`                           | `13b14ef7384f1eb497ba4787b55e27597507a329` |
| `torch2trt-GitHub`                       | `4e820ae31b4e35d59685935223b05b2e11d47b03` |

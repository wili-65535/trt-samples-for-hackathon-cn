# Multi Device

+ Example to show `engine_bytes` can be shared cross devices, but `engine` can not.

+ Steps to run.

```shell
python3 main.py             # run all supported Python cases
python3 main.py PlanSharing # deserialize the same plan on both GPUs
python3 main.py MLP --graph # shard SwiGLU weights across GPUs and replay the collective
python3 main.py BufferTransfer # transfer buffers between two engines
cd C++ && make build && ./main.exe   # loading one plan onto N GPUs: sequential vs std::async
```

`PlanSharing` builds one plan and deserializes it on both GPUs. Each engine runs the same inputs and is checked against NumPy.

`MLP` puts half the SwiGLU weights on each GPU and merges partial results with TensorRT DistCollective and NCCL AllReduce.
Each rank validates three inputs against the unsharded MLP. With `--graph`, each rank also captures the fixed-address enqueue and verifies replay with different inputs.

## Loading one plan onto N GPUs (`C++/main.exe`)

Because an `ICudaEngine` cannot be shared across devices, a multi-GPU process must deserialize the
same plan once per device. On a large plan that is real startup cost, and the obvious fix is to do
the N deserializations concurrently. Whether that helps is not obvious: host-side work (parsing,
allocation, kernel tables) parallelises, an H2D weight copy over a shared root complex does not.

Measured on 4x B200, TensorRT 11.1.0.106, an 18 MiB plan (8 convolutions, 256 channels), best of 3:

| | wall time | per-device |
| --- | --: | --: |
| sequential | 4.9 ms | 1.2 ms each |
| parallel (`std::async`) | **2.4 ms** | 1.4–2.1 ms each |

**2.02x on 4 GPUs — 50% of linear.** Worth doing, but not the 4x the shape of the problem suggests:
each individual deserialization gets *slower* under contention (1.2 ms → 1.4–2.1 ms), which is the
signature of a shared resource rather than four independent loads.

### Three traps, all of which fail quietly

1. **`cudaSetDevice` is per-thread.** A thread started by `std::async` inherits nothing and begins on
   device 0. Forget to set the device inside the worker and all N engines land on one GPU — the run
   still succeeds, and the "parallel" number is meaningless.
2. **`std::async` without a launch policy may not start a thread at all.** The default policy is
   allowed to defer the work until `.get()`, which would silently turn this into the sequential
   case. `std::launch::async` forces a real thread.
3. **Identical weights make the plan too small to measure.** Pointing all 8 convolutions at one
   weight buffer gives a **2 MiB** plan instead of 18 MiB, because TensorRT deduplicates identical
   weights in the engine — and 2 MiB deserializes too fast to time. (The same trap bit the engine
   size comparison in `05-Tool/OnnxVisualization`, where `nn.TransformerEncoder` deep-copies one
   layer N times.)

Re-expressed from the idea in the internal `samples_internal/deserializeTimer`; no code was taken
from it.

## BufferTransfer

`python3 main.py BufferTransfer` 在两个独立流上串联两个 TensorRT engine，各执行一次取负。单卡时比较同卡 DtoD 复制和锁页主存中转。双卡时把两个 engine 放在 GPU 0 和 GPU 1，检查从 GPU 1 到 GPU 0 的 peer 访问能力，验证锁页主存中转以及硬件允许时的直接 P2P 复制。每条路线检查 256 个元素。

```bash
CUDA_VISIBLE_DEVICES=0 python3 main.py BufferTransfer
python3 main.py BufferTransfer
```

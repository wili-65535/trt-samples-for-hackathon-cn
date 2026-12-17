# CUDA PTX 与 SASS 学习路线

从一条 CUDA C++ 语句开始，沿着 **CUDA C++ → PTX → cubin → SASS** 追到 GPU 实际执行的指令。PTX 是虚拟指令集，SASS 是对目标 GPU 机器码的反汇编。PTX 的虚拟寄存器、指令顺序和分支形态可以在生成 SASS 时改变。第一节用 RTX PRO 5000 Blackwell 的 `sm_120` 演示。 [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) · [CUDA Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html)

## 学习路线

| 阶段                  | 动手实验                                                                                                                                                           | 过关标准                                                                                                           |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------ |
| 1. 从源码追到机器码   | 用下面的 SAXPY，顺着线程索引、边界检查、加载、算术和写回读完 PTX，再追一遍 SASS。                                                                                  | 给定一个线程的 `blockIdx.x` 和 `threadIdx.x`，能指出它访问哪些字节，或从哪条指令退出。                             |
| 2. 类型、舍入与优化   | 比较 `FMAD=true` 和 `FMAD=false`，再把元素类型改为 `double`。                                                                                                      | 解释 `FFMA` 与 `FMUL` 加 `FADD` 的舍入差异，找出随类型变化的地址步长和算术指令。                                   |
| 3. 内存空间与访存     | 改变向量访问 stride，再写一个使用 shared memory 的分块转置。                                                                                                       | 从 PTX 识别 global/shared load、store 与地址计算，预测访存合并和 shared memory bank conflict，再用 profiler 核对。 |
| 4. Warp、同步与控制流 | 分别用 shared memory 和 warp shuffle 写一个 block reduction，观察 `shfl.sync`、`bar.sync` 及对应 SASS。                                                            | 说清哪些线程交换数据、哪些线程必须同步，并用不同输入长度验证。                                                     |
| 5. 对照 GPU 与工具链  | 用同一源码编译 `sm_100` 和 `sm_120`，用 `nvdisasm` 看指令，用 `cuobjdump --dump-resource-usage` 看寄存器、栈与 shared memory。                                     | 给每份结果标注工具链版本和 SM，解释同一语义为什么能生成不同指令。                                                  |
| 6. 用测量验证推断     | 用 `-lineinfo` 构建规模更大的实验，在 Nsight Compute 的 Source 页对照源码与 SASS，并看内存事务、寄存器占用和 warp stall。之后再学目标架构支持的 Tensor Core 指令。 | 从指令提出一个性能假设，用同一设备上的可重复实验检验。                                                             |

学习具体指令时，查所用 GPU 的指令表。Nsight Compute 的 Source 页可以对齐源码位置和 SASS。 [Blackwell 指令表](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#blackwell-and-rubin-instruction-set) · [Nsight Compute Source 页](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html#source-page)

## 第一节 · SAXPY

[saxpy.cu](saxpy.cu) 对每个有效元素计算 `y[i] = alpha * x[i] + y[i]`。`blockIdx.x * blockDim.x + threadIdx.x` 将 block 编号与线程编号合成全局下标。Host 端启动 3 个 block，每个 block 含 128 个线程，只更新前 257 个元素，并检查后 127 个位置仍为初值。输入使用可精确表示的小整数值，结果可以直接比较。

在 `cookbook/90-Misc/PTX/` 下执行。`make all` 只编译和反汇编，`make run` 才调用 GPU。

```bash
make all
make run
```

手动执行以下三步可得到同样的产物。第二步直接用第一步的 PTX 组装 cubin。

```bash
mkdir -p output/sm_120-fmad-true
nvcc -O3 --fmad=true -arch=compute_120 --ptx saxpy.cu \
    -o output/sm_120-fmad-true/saxpy.ptx
nvcc -O3 --fmad=true -arch=sm_120 --cubin output/sm_120-fmad-true/saxpy.ptx \
    -o output/sm_120-fmad-true/saxpy.cubin
cuobjdump --dump-sass --function saxpy output/sm_120-fmad-true/saxpy.cubin \
    > output/sm_120-fmad-true/saxpy.sass
```

`compute_120` 选择生成 PTX 时的虚拟架构。`sm_120` 让汇编器生成给目标 GPU 的机器码。源码中的 `extern "C"` 保留 `saxpy` 符号名，便于按名称过滤。`nvdisasm output/sm_120-fmad-true/saxpy.cubin` 也能反汇编，并可显示更细的 ELF 和控制流信息。 [NVCC 选项](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#nvcc-command-options) · [cuobjdump 与 nvdisasm](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#differences-between-cuobjdump-and-nvdisasm)

下面读的是 CUDA 13.4.59 实际生成的 [PTX 快照](reference/saxpy-sm120.ptx) 和 [SASS 快照](reference/saxpy-sm120.sass)。参数依次为 `alpha, x, y, n`。

### 逐行读 PTX

用 `nl -ba reference/saxpy-sm120.ptx` 对照行号。

| 行     | 代码                                         | 含义                                                                                         |
| ------ | -------------------------------------------- | -------------------------------------------------------------------------------------------- |
| 1–8    | 编译器注释与空行                             | 记录 NVVM、工具链版本和构建号。                                                              |
| 9      | `.version 9.4`                               | 文本采用 PTX ISA 9.4。                                                                       |
| 10     | `.target sm_120`                             | 声明此 PTX 使用 SM120 的目标特性。                                                           |
| 11     | `.address_size 64`                           | 地址采用 64 位表示。                                                                         |
| 13     | `// .globl saxpy`                            | 编译器生成的符号注释。                                                                       |
| 15     | `.visible .entry saxpy(`                     | 定义一个可从 Host 启动的 kernel 入口。                                                       |
| 16     | `.param .f32 saxpy_param_0`                  | `alpha` 是 32 位浮点参数。                                                                   |
| 17     | `.param .u64 .ptr .align 1 saxpy_param_1`    | `x` 是 64 位指针。`.align 1` 是 PTX 指针参数声明里的对齐保证。                               |
| 18     | `.param .u64 .ptr .align 1 saxpy_param_2`    | `y` 是另一个 64 位指针。C++ 中的 `float` 元素仍按类型要求对齐。                              |
| 19–21  | `.param .u32 saxpy_param_3`，随后 `)` 与 `{` | 声明无符号长度 `n`，结束参数表并开始函数体。                                                 |
| 22     | `.reg .pred %p<2>;`                          | 声明两个虚拟谓词寄存器名，下方使用 `%p1`。                                                   |
| 23     | `.reg .b32 %r<10>;`                          | 声明 32 位虚拟寄存器。后续指令决定如何把这些比特解释为整数或浮点数。                         |
| 24     | `.reg .b64 %rd<8>;`                          | 声明 64 位虚拟寄存器，用于指针和偏移。                                                       |
| 26     | `ld.param.b32 %r2, [saxpy_param_0];`         | 从参数空间取出 `alpha` 的 32 个比特。                                                        |
| 27     | `ld.param.b64 %rd1, [saxpy_param_1];`        | 读取 `x` 的通用地址。                                                                        |
| 28     | `ld.param.b64 %rd2, [saxpy_param_2];`        | 读取 `y` 的通用地址。                                                                        |
| 29     | `ld.param.b32 %r3, [saxpy_param_3];`         | 读取长度 `n`。                                                                               |
| 30     | `mov.u32 %r4, %ctaid.x;`                     | 读取 block 编号 `blockIdx.x`。                                                               |
| 31     | `mov.u32 %r5, %ntid.x;`                      | 读取 block 的 X 维线程数 `blockDim.x`。                                                      |
| 32     | `mov.u32 %r6, %tid.x;`                       | 读取 block 内的线程编号 `threadIdx.x`。                                                      |
| 33     | `mad.lo.s32 %r1, %r4, %r5, %r6;`             | 得到 `i = blockIdx.x * blockDim.x + threadIdx.x`，保留低 32 位。                             |
| 34     | `setp.ge.u32 %p1, %r1, %r3;`                 | 按无符号整数比较 `i >= n`，结果写入 `%p1`。                                                  |
| 35     | `@%p1 bra $L__BB0_2;`                        | 越界线程跳到结束标签，其余线程向下执行。                                                     |
| 36     | `cvta.to.global.u64 %rd3, %rd1;`             | 将 `x` 的通用地址转换为 global 地址。                                                        |
| 37     | `cvta.to.global.u64 %rd4, %rd2;`             | 对 `y` 做相同的地址空间转换。                                                                |
| 38     | `mul.wide.u32 %rd5, %r1, 4;`                 | 计算 `i * sizeof(float)`，将结果保存为 64 位字节偏移。                                       |
| 39     | `add.s64 %rd6, %rd3, %rd5;`                  | 得到 `&x[i]`。                                                                               |
| 40     | `ld.global.nc.b32 %r7, [%rd6];`              | 通过 non-coherent 的只读加载路径读取 `x[i]`。两个数组在 Host 端独立分配，kernel 只读取 `x`。 |
| 41     | `add.s64 %rd7, %rd4, %rd5;`                  | 得到 `&y[i]`。                                                                               |
| 42     | `ld.global.b32 %r8, [%rd7];`                 | 读取更新前的 `y[i]`。                                                                        |
| 43     | `fma.rn.f32 %r9, %r2, %r7, %r8;`             | 计算 `alpha * x[i] + y[i]`，融合结果以 round-to-nearest-even 做一次 FP32 舍入。              |
| 44     | `st.global.b32 [%rd7], %r9;`                 | 把结果写回 `y[i]`。                                                                          |
| 45     | `$L__BB0_2:`                                 | 越界线程的跳转目标，正常路径也会顺序执行到此。                                               |
| 46、48 | `ret;` 与 `}`                                | 当前线程结束，函数体关闭。                                                                   |

PTX 的 `.reg` 声明描述的是虚拟寄存器。用 `cuobjdump --dump-resource-usage output/sm_120-fmad-true/saxpy.cubin` 可查看组装后的资源。本次结果为 `REG:10 STACK:0 SHARED:0 LOCAL:0`。 [PTX 状态空间与指令参考](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)

### 逐条读 SM120 SASS

用反汇编里的十六进制字节偏移定位。开头的 `code for sm_120`、`Function : saxpy` 和 `.headerflags` 是元数据。指令右侧与下一行的两个 64 位字组成该指令的 128 位编码，因此此处相邻指令的偏移相差 `0x10` 字节。

`R` 是一般寄存器，`UR` 是 uniform 寄存器，`SR_` 是硬件特殊寄存器，`P` 是谓词寄存器，`PT` 表示恒真谓词。参数和启动常量通过 `c[0x0][offset]` 读出。下表的偏移与寄存器编号对应这份 cubin。 [Blackwell 操作数与指令表](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#blackwell-and-rubin-instruction-set)

可用 `nvdisasm` 的 `EIATTR_PARAM_CBANK` 和 `EIATTR_KPARAM_INFO` 核对参数映射。本次参数区从 `0x380` 开始，`alpha`、`x`、`y`、`n` 的区内偏移分别为 `0x0`、`0x8`、`0x10`、`0x18`。将相对偏移加到基址上，就得到下面几条参数加载使用的地址。

| 偏移          | 指令                                   | 含义                                                                   |
| ------------- | -------------------------------------- | ---------------------------------------------------------------------- |
| `0000`        | `LDC R1, c[0x0][0x37c]`                | 编译器序言从常量区初始化 `R1`。下面的 SAXPY 数据流未读取它。           |
| `0010`        | `S2R R0, SR_TID.X`                     | 把当前线程的 `threadIdx.x` 读入 `R0`。                                 |
| `0020`        | `S2UR UR4, SR_CTAID.X`                 | 把当前 block 编号读入 uniform 寄存器。一个 warp 的线程共享这个编号。   |
| `0030`        | `LDCU UR5, c[0x0][0x398]`              | 读取 kernel 参数 `n`。                                                 |
| `0040`        | `LDC R7, c[0x0][0x360]`                | 从启动常量读取 `blockDim.x`。                                          |
| `0050`        | `IMAD R7, R7, UR4, R0`                 | 整数乘加得到下标 `i`，结果写进 `R7`。                                  |
| `0060`        | `ISETP.GE.U32.AND P0, PT, R7, UR5, PT` | 执行无符号比较 `i >= n`，比较结果与恒真谓词合并后写入 `P0`。           |
| `0070`        | `@P0 EXIT`                             | `P0` 为真的线程直接退出，对应 PTX 中受谓词控制的跳转与返回。           |
| `0080`        | `LDC.64 R2, c[0x0][0x388]`             | 读取 `x` 基地址到 `R2:R3`。                                            |
| `0090`        | `LDCU.64 UR4, c[0x0][0x358]`           | 读取后续 global memory 指令使用的 uniform 描述符操作数。`UR4` 被复用。 |
| `00a0`        | `LDCU UR6, c[0x0][0x380]`              | 读取 `alpha` 到 `UR6`。                                                |
| `00b0`        | `LDC.64 R4, c[0x0][0x390]`             | 读取 `y` 基地址到 `R4:R5`。                                            |
| `00c0`        | `IMAD.WIDE.U32 R2, R7, 0x4, R2`        | 把基址 `x` 加上 `i * 4`，得到 64 位元素地址。                          |
| `00d0`        | `LDG.E.CONSTANT R2, desc[UR4][R2.64]`  | 从该地址读取只读输入 `x[i]`。`R2` 现在保存元素值。                     |
| `00e0`        | `IMAD.WIDE.U32 R4, R7, 0x4, R4`        | 同理得到 `&y[i]`。                                                     |
| `00f0`        | `LDG.E R7, desc[UR4][R4.64]`           | 读取原来的 `y[i]`。此前保存在 `R7` 中的下标已用完。                    |
| `0100`        | `FFMA R7, R2, UR6, R7`                 | 计算 `x[i] * alpha + y[i]`，融合结果写回 `R7`。                        |
| `0110`        | `STG.E desc[UR4][R4.64], R7`           | 使用之前保留的 `&y[i]` 将结果写回。                                    |
| `0120`        | `EXIT`                                 | 正常路径的线程结束。                                                   |
| `0130`        | `BRA 0x130`                            | 跳到自身，位于正常路径的 `EXIT` 之后。                                 |
| `0140`–`01f0` | `NOP`                                  | 反汇编器打印的末尾填充，正常算法路径不执行这些指令。                   |

对照两份产物时，先找三处变化：

- **索引。** PTX 读三种特殊寄存器。SASS 在这里从启动常量读取 `blockDim.x`，用 uniform 寄存器保存 block 编号。
- **寻址。** PTX 先乘出偏移再分别相加。SASS 为每个基址用一条 `IMAD.WIDE.U32` 组合计算。
- **边界。** PTX 条件跳转到 `ret`。SASS 在越界谓词为真时直接 `EXIT`。

### 第一个实验 · 拆开乘加

```bash
make all FMAD=false
make run FMAD=false
diff -u output/sm_120-fmad-true/saxpy.ptx output/sm_120-fmad-false/saxpy.ptx
grep -E 'FFMA|FMUL|FADD' output/sm_120-fmad-*/saxpy.sass
```

本例关闭融合后，PTX 出现 `mul.rn.f32` 和 `add.rn.f32`，SASS 出现 `FMUL` 和 `FADD`。两种构建对小整数输入都能通过检查。若要观察舍入差异，可再构造 `alpha = 1 + 2⁻²³`、`x = 1 - 2⁻²³`、`y = -1`，分别用融合与分步运算作 CPU 参考。 [NVCC 编译选项](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#nvcc-command-options)

接下来手算 `i = 255`、`256`、`257` 对应的字节偏移，在 SASS 中分别追到写回或提前退出。再把数组元素和 `alpha` 改为 `double`，比较步长、算术指令和寄存器用量。

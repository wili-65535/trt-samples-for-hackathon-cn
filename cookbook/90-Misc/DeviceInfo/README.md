# Device Info

```bash
python3 main.py
```

The example uses CUDA Python to report properties of CUDA-visible GPUs, including memory and launch limits.
The CUDA clock attributes describe device capabilities. When `nvidia-smi` is available, the example matches its
live readings by UUID and reports current clocks, temperature, power, and utilization. A GPU with no matching
telemetry still gets a CUDA property report.

If CUDA-enabled PyTorch is installed, the example checks its device count and compares the properties it exposes
with CUDA Runtime values. It matches by UUID when PyTorch exposes one and uses the device index otherwise.
A mismatch fails the example. With no CUDA-enabled PyTorch, the CUDA and `nvidia-smi` reports still run.

The [NVIDIA RTX PRO 5000 Blackwell snapshot](output/rtx-pro-5000-blackwell.txt) records two GPUs.
Each reports compute capability 12.0, 110 streaming multiprocessors, and 50,819,694,592 bytes of CUDA-visible memory.

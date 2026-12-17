# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import csv
import subprocess
from uuid import UUID

from cuda.bindings import runtime as cudart

# Report name, CUDA property name, and PyTorch property name.
SHARED_FIELDS = (
    ("compute_capability_major", "major", "major"),
    ("compute_capability_minor", "minor", "minor"),
    ("total_memory_bytes", "totalGlobalMem", "total_memory"),
    ("multiprocessor_count", "multiProcessorCount", "multi_processor_count"),
    ("l2_cache_bytes", "l2CacheSize", "L2_cache_size"),
    ("memory_bus_width_bits", "memoryBusWidth", "memory_bus_width"),
    ("warp_size", "warpSize", "warp_size"),
    ("max_threads_per_block", "maxThreadsPerBlock", "max_threads_per_block"),
    ("max_threads_per_multiprocessor", "maxThreadsPerMultiProcessor", "max_threads_per_multi_processor"),
    ("shared_memory_per_block_bytes", "sharedMemPerBlock", "shared_memory_per_block"),
    ("shared_memory_per_block_optin_bytes", "sharedMemPerBlockOptin", "shared_memory_per_block_optin"),
    ("shared_memory_per_multiprocessor_bytes", "sharedMemPerMultiprocessor", "shared_memory_per_multiprocessor"),
    ("registers_per_multiprocessor", "regsPerMultiprocessor", "regs_per_multiprocessor"),
    ("pci_domain_id", "pciDomainID", "pci_domain_id"),
    ("pci_bus_id", "pciBusID", "pci_bus_id"),
    ("pci_device_id", "pciDeviceID", "pci_device_id"),
    ("integrated", "integrated", "is_integrated"),
    ("multi_gpu_board", "isMultiGpuBoard", "is_multi_gpu_board"),
)
CUDA_FIELDS = (
    ("ecc_enabled", "ECCEnabled"),
    ("async_engine_count", "asyncEngineCount"),
    ("managed_memory", "managedMemory"),
    ("concurrent_managed_access", "concurrentManagedAccess"),
    ("memory_pools_supported", "memoryPoolsSupported"),
    ("gpu_direct_rdma_supported", "gpuDirectRDMASupported"),
    ("cooperative_launch", "cooperativeLaunch"),
    ("cluster_launch", "clusterLaunch"),
    ("max_grid_size", "maxGridSize"),
    ("max_threads_dim", "maxThreadsDim"),
    ("registers_per_block", "regsPerBlock"),
)
CLOCK_FIELDS = (
    ("sm_clock_rate_khz", cudart.cudaDeviceAttr.cudaDevAttrClockRate, "clock_rate"),
    ("memory_clock_rate_khz", cudart.cudaDeviceAttr.cudaDevAttrMemoryClockRate, "memory_clock_rate"),
)
SMI_FIELDS = (
    ("driver_version", "driver_version"),
    ("temperature_c", "temperature.gpu"),
    ("power_w", "power.draw"),
    ("gpu_utilization_percent", "utilization.gpu"),
    ("current_sm_clock_mhz", "clocks.sm"),
    ("current_memory_clock_mhz", "clocks.mem"),
)


def cuda_value(function, *args):
    status, value = function(*args)
    if status != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"{function.__name__}{args} failed: {status.name}")
    return value


def cuda_properties(device_index):
    properties = cuda_value(cudart.cudaGetDeviceProperties, device_index)
    fields = {"name": properties.name.decode(), "uuid": str(UUID(bytes=properties.uuid.bytes))}
    fields.update((field, getattr(properties, cuda_name)) for field, cuda_name, _ in SHARED_FIELDS)
    fields.update((field, getattr(properties, cuda_name)) for field, cuda_name in CUDA_FIELDS)
    fields.update((field, cuda_value(cudart.cudaDeviceGetAttribute, attribute, device_index)) for field, attribute, _ in CLOCK_FIELDS)
    return fields


def smi_telemetry():
    query = ",".join(["uuid", *(smi_name for _, smi_name in SMI_FIELDS)])
    try:
        result = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        print(f"nvidia-smi telemetry unavailable: {error}")
        return {}

    telemetry = {}
    for row in csv.reader(result.stdout.splitlines()):
        if row:
            device_uuid = row[0].strip().lower().removeprefix("gpu-")
            telemetry[device_uuid] = {field: value.strip() for (field, _), value in zip(SMI_FIELDS, row[1:], strict=True)}
    return telemetry


def check_pytorch(cuda_devices):
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        print("\nPyTorch skipped: package unavailable")
        return

    if torch.version.cuda is None:
        print("\nPyTorch skipped: CUDA build unavailable")
        return

    device_count = torch.cuda.device_count()
    print(f"\nPyTorch {torch.__version__} (CUDA {torch.version.cuda}), device count: {device_count}")
    if device_count != len(cuda_devices):
        raise RuntimeError(f"PyTorch sees {device_count} CUDA devices, CUDA Runtime sees {len(cuda_devices)}")

    by_uuid = {fields["uuid"]: fields for fields in cuda_devices}
    for device_index in range(device_count):
        with torch.cuda.device(device_index):
            properties = torch.cuda.get_device_properties(device_index)
            torch_uuid = getattr(properties, "uuid", None)
            fields = {"name": properties.name}
            if torch_uuid is not None:
                fields["uuid"] = str(torch_uuid).lower().removeprefix("gpu-")
            # Some PyTorch versions expose fewer properties. Its clock getters may use the current device.
            for field, _, torch_name in (*SHARED_FIELDS, *CLOCK_FIELDS):
                value = getattr(properties, torch_name, None)
                if value is not None:
                    fields[field] = value

        device_uuid = fields.get("uuid", cuda_devices[device_index]["uuid"])
        expected = by_uuid.pop(device_uuid, None)
        if expected is None:
            raise RuntimeError(f"Unexpected PyTorch CUDA device {device_index}: {device_uuid}")
        differences = [f"{key}: CUDA={expected[key]!r}, PyTorch={value!r}" for key, value in fields.items() if expected[key] != value]
        if differences:
            raise RuntimeError(f"PyTorch CUDA device {device_index} ({device_uuid}) differs: {', '.join(differences)}")
        identifier = device_uuid if torch_uuid is not None else "matched by CUDA device index"
        print(f"  Device {device_index} ({identifier}): {len(fields)} fields match CUDA Runtime")


def main():
    runtime_version = cuda_value(cudart.cudaRuntimeGetVersion)
    status, device_count = cudart.cudaGetDeviceCount()
    if status == cudart.cudaError_t.cudaErrorNoDevice:
        device_count = 0
    elif status != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaGetDeviceCount() failed: {status.name}")
    print(f"CUDA Runtime {runtime_version // 1000}.{runtime_version % 1000 // 10}, device count: {device_count}")
    cuda_devices = [cuda_properties(device_index) for device_index in range(device_count)]
    telemetry = smi_telemetry() if cuda_devices else {}
    for device_index, fields in enumerate(cuda_devices):
        print(f"\nCUDA device {device_index}")
        for field, value in fields.items():
            print(f"  {field}: {value}")

        readings = telemetry.get(fields["uuid"])
        if readings is None:
            print("  nvidia-smi telemetry: unavailable for this UUID")
        else:
            print("  nvidia-smi telemetry")
            for field, value in readings.items():
                print(f"    {field}: {value}")

    check_pytorch(cuda_devices)
    print("\nFinish")


if __name__ == "__main__":
    main()

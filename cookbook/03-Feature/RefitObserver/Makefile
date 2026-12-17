# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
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

# TensorRT 11.2 added IRefitterObserver. The system install may still be older, so this example
# builds against an unpacked TensorRT >= 11.2 tarball pointed at by TRT_OBSERVER_PATH.
TRT_OBSERVER_PATH ?= /work/trt/TensorRT-11.3.0.93
CUDA_PATH         ?= /usr/local/cuda

all: main.exe

main.exe: main.cpp
	g++ -std=c++17 -O2 -w \
		-I$(TRT_OBSERVER_PATH)/include -I$(CUDA_PATH)/include \
		$< \
		-L$(TRT_OBSERVER_PATH)/lib -lnvinfer -lnvonnxparser \
		-L$(CUDA_PATH)/lib64 -lcudart \
		-Wl,-rpath,$(TRT_OBSERVER_PATH)/lib \
		-o $@

.PHONY: build
build:
	make clean; make all -j

.PHONY: clean
clean:
	rm -rf *.d *.o *.exe

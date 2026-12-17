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

cmake_minimum_required(VERSION 3.18)
project(CuptiMemcpyCount LANGUAGES CXX)

find_package(CUDAToolkit REQUIRED)
find_path(TENSORRT_INCLUDE_DIR NvInferRuntime.h REQUIRED)
find_library(TENSORRT_LIBRARY nvinfer REQUIRED)

add_executable(cupti_memcpy main.cpp)
target_compile_features(cupti_memcpy PRIVATE cxx_std_17)
target_include_directories(cupti_memcpy PRIVATE "${TENSORRT_INCLUDE_DIR}")
target_link_libraries(cupti_memcpy PRIVATE CUDA::cudart CUDA::cupti "${TENSORRT_LIBRARY}")

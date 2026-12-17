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

cmake_minimum_required(VERSION 3.18)
project(hybrid_inference LANGUAGES CXX)

find_package(Torch REQUIRED)
if(NOT EXISTS "${TORCHTRT_RUNTIME_LIBRARY}")
    message(FATAL_ERROR "Set TORCHTRT_RUNTIME_LIBRARY to libtorchtrt_runtime.so")
endif()

add_executable(hybrid_inference inference.cpp)
target_compile_features(hybrid_inference PRIVATE cxx_std_20)
# The runtime registers operators via static initializers.
target_link_libraries(hybrid_inference PRIVATE "${TORCH_LIBRARIES}" "-Wl,--no-as-needed" "${TORCHTRT_RUNTIME_LIBRARY}" "-Wl,--as-needed")

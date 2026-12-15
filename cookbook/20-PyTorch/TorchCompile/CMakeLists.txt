# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.18)
project(aoti_inference LANGUAGES CXX)

find_package(Torch REQUIRED)

add_executable(aoti_inference inference.cpp)
target_compile_features(aoti_inference PRIVATE cxx_std_20)
target_link_libraries(aoti_inference PRIVATE "${TORCH_LIBRARIES}")

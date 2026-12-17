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

TRT_COOKBOOK_PATH ?= $(shell d="$(abspath $(dir $(lastword $(MAKEFILE_LIST))))"; while [ "$$d" != "/" ] && [ ! -f "$$d/include/Makefile.inc" ]; do d=$$(dirname "$$d"); done; echo "$$d")
include $(TRT_COOKBOOK_PATH)/include/Makefile.inc

PLUGIN_CU  := $(shell find . -name '*.cu')
PLUGIN_O   := $(PLUGIN_CU:.cu=.o)
PLUGIN_SO  := $(filter-out ./cookbookHelper.o, $(PLUGIN_O))
PLUGIN_SO  := $(PLUGIN_SO:.o=.so)

.PHONY: all
all: $(PLUGIN_SO)

$(PLUGIN_SO): %.so: %.o cookbookHelper.o
	$(COMMAND_SO)

%.o: %.cu
	$(COMMAND_O)

.PHONY: build
build:
	make clean
	pushd ../BasicExample               && make build && cp AddScalarPlugin.so ../APIs/AddScalarPluginV3.so
	pushd ../BasicExample-V2-deprecated && make build && cp AddScalarPlugin.so ../APIs/AddScalarPluginV2.so

.PHONY: clean
clean:
	rm -rf *.d *.o *.so *.exe

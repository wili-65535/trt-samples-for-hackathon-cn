# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

NVCC ?= nvcc
CUOBJDUMP ?= cuobjdump
SM ?= 120
FMAD ?= true
OUTPUT ?= output/sm_$(SM)-fmad-$(FMAD)
NVCC_FLAGS := -O3 --fmad=$(FMAD)

.DELETE_ON_ERROR:
.PHONY: all run

all: $(OUTPUT)/saxpy.ptx $(OUTPUT)/saxpy.sass

run: $(OUTPUT)/saxpy
	./$(OUTPUT)/saxpy

$(OUTPUT):
	mkdir -p "$@"

$(OUTPUT)/saxpy.ptx: saxpy.cu | $(OUTPUT)
	$(NVCC) $(NVCC_FLAGS) -arch=compute_$(SM) --ptx "$<" -o "$@"

$(OUTPUT)/saxpy.cubin: $(OUTPUT)/saxpy.ptx
	$(NVCC) $(NVCC_FLAGS) -arch=sm_$(SM) --cubin "$<" -o "$@"

$(OUTPUT)/saxpy.sass: $(OUTPUT)/saxpy.cubin
	$(CUOBJDUMP) --dump-sass --function saxpy "$<" > "$@"

$(OUTPUT)/saxpy: saxpy.cu | $(OUTPUT)
	$(NVCC) $(NVCC_FLAGS) -arch=sm_$(SM) "$<" -o "$@"

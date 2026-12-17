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

"""The entry point named in `pyproject.toml`.

It takes no arguments and returns argument-group instances. `polygraphy run`
parses these after all of its own argument groups, in the order given here.
"""

from polygraphy_cookbook_ref.args import CookbookRefRunnerArgs

def export_argument_groups():
    return [CookbookRefRunnerArgs()]

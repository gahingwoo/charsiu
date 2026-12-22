#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# The first half of tools/cpu_ci_bench.sh, for a cib run of a few minutes.
KERN_ONLY=1 exec bash "$(dirname "$0")/cpu_ci_bench.sh"

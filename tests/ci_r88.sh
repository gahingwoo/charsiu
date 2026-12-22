#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# what the RK3588 mode work runs on an arm64 CI host, and the board kit built
set -eu
cd "$(dirname "$0")/.."
bash tests/ci_r88_cpu.sh
bash tests/mode_front.sh
bash tests/ci_r88_model.sh
make -s rk3588-modes-kit && ls build/kit-rk3588-modes

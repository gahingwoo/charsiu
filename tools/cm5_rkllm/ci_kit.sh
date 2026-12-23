#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# On an arm64 CI runner: build rkllm_ask, run the dry test, and put everything
# of the kit but the models and Rockchip's library into build/kit-cm5-rkllm.
# Needs build/charsiu_membw.aarch64. Run it from the top of the tree.
set -euo pipefail
S=tools/cm5_rkllm K=build/kit-cm5-rkllm W=$(mktemp -d)
RK=https://raw.githubusercontent.com/airockchip/rknn-llm/release-v1.3.1/rkllm-runtime/Linux/librkllm_api
DEB=https://github.com/gahingwoo/charsiu/releases/download/v0.4.1/charsiu_0.4.1_arm64.deb
get() { curl -fsSL --retry 3 -o "$2" "$1"; echo "$3  $2" | sha256sum -c; }
get $RK/include/rkllm.h "$W/rkllm.h" 4ad19442de58df1b7d1ed0884ed75b8d4b5107cc4e75b7e44900b1f95a32c57c
get $RK/aarch64/librkllmrt.so "$W/librkllmrt.so" f25e9b099db08aaacd0a3ac62b4697d3951d6ae61ae41ea09f6702cfa89eb32c
get $DEB "$W/charsiu.deb" 417c89322bfac738bbedb25682853b5926349d48b3f2db7b549e3dcb1c280d7f
mkdir -p $K
g++ -O2 -Wall -Wextra -I"$W" -static-libstdc++ -static-libgcc -o $K/rkllm_ask $S/rkllm_ask.cpp -ldl
g++ -O2 -Wall -I"$W" -shared -fPIC -o "$W/stub.so" tests/cm5_rkllm_stub.cpp
echo "the real library: $($K/rkllm_ask "$W/librkllmrt.so" symbols)"
bash tests/cm5_rkllm_dry.sh $K/rkllm_ask "$W/stub.so"
dpkg-deb -x "$W/charsiu.deb" "$W/deb"
cp "$W/deb/opt/charsiu/charsiu_run" $K/
cp build/charsiu_membw.aarch64 $K/charsiu_membw
cp $S/kit.py $S/boot-*.sh $S/README.txt tests/chat_quality.sh tests/chat_quality.py tests/chat_quality.txt tests/corpus/long.txt $K/
(cd $K && sha256sum -- * > "$W/sums" && mv "$W/sums" SHA256SUMS && cat SHA256SUMS)

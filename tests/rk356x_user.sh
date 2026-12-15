#!/bin/sh
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# The user layer on a made-up RK3566 and RK3568 (CHARSIU_SOC_ROOT), on the
# desk: no board, no network, nothing installed.
#
#   charsiu-lib.sh   both chips read as rk356x, from a bound rocket core
#                    (rockchip,rk3568-rknn-core) or from the machine's
#                    compatible, and are named RK3566 or RK3568
#   charsiu-runner   passes CHARSIU_NPU=1 and none of the RK3576/RK3588
#                    knobs (activation quantising, int4, the weight cache)
#   the installer    (--dry-run, aarch64 only, as the installer is) says the NPU needs the out-of-tree rocket
#                    fixes and where they are, never offers Armbian's kernel
#                    or any other on this chip, tells a rocket that does not
#                    know the chip from one that is only not loaded, and
#                    says what a working NPU does here (the prompt only)
#
# charsiu-doctor's RK356x cases are in tests/doctor_fake_root.sh, the model
# picks in tests/get_models.sh.
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
SCR="$HERE/scripts"
T=$(mktemp -d); [ -n "${KEEP:-}" ] || trap 'rm -rf "$T"' EXIT; [ -n "${KEEP:-}" ] && echo "kept $T"
FAIL=0
has() {
	if printf '%s\n' "$1" | grep -qF -- "$2"; then :; else
		echo "FAIL [$3]: no line with: $2"; FAIL=1; fi
}
hasnt() {
	if printf '%s\n' "$1" | grep -qF -- "$2"; then
		echo "FAIL [$3]: unexpected line with: $2"; FAIL=1; fi
}
eq() { [ "$1" = "$2" ] || { echo "FAIL [$3]: got '$1', want '$2'"; FAIL=1; }; }

# machine ROOT SOC: a device tree that says which chip
machine() {
	mkdir -p "$1/proc/device-tree"
	printf 'lckfb,tspi\0rockchip,%s\0' "$2" > "$1/proc/device-tree/compatible"
}
# npu_node ROOT STATUS: the NPU in the device tree, as the fork's dtsi has it
npu_node() {
	mkdir -p "$1/proc/device-tree/npu@fde40000"
	printf 'rockchip,rk3568-rknn-core\0' > "$1/proc/device-tree/npu@fde40000/compatible"
	printf '%s\0' "$2" > "$1/proc/device-tree/npu@fde40000/status"
}
lib() { CHARSIU_SOC_ROOT=$1 sh -c '. "$0"; charsiu_soc; charsiu_soc_label' "$SCR/charsiu-lib.sh"; }

# ---- charsiu_soc and charsiu_soc_label --------------------------------------
for soc in rk3566 rk3568; do
	SN=$(echo "$soc" | tr a-z A-Z)
	machine "$T/$soc" "$soc"
	eq "$(lib "$T/$soc" | tr '\n' ' ')" "rk356x $SN " "$soc-dt"
	# a bound core says rk3568-rknn-core on both chips
	c="$T/$soc/sys/bus/platform/drivers/rocket/fde40000.npu/of_node"
	mkdir -p "$c"; printf 'rockchip,rk3568-rknn-core\0' > "$c/compatible"
	eq "$(lib "$T/$soc" | tr '\n' ' ')" "rk356x $SN " "$soc-core"
done
eq "$(CHARSIU_SOC=rk356x lib "$T/none" | tr '\n' ' ')" "rk356x RK3566/RK3568 " env
echo "ok  charsiu_soc: RK3566 and RK3568 are rk356x, named by the machine's compatible"

# ---- charsiu-runner ---------------------------------------------------------
: > "$T/m.gguf"; : > "$T/accel"
printf '[model]\npath = %s\n' "$T/m.gguf" > "$T/c.ini"
show() { CHARSIU_CONFIG="$T/c.ini" CHARSIU_SOC=$1 CHARSIU_ACCEL_DEV="$T/accel" \
	CHARSIU_RUN_BIN=/bin/true sh "$SCR/charsiu-runner" --show 2>&1; }
o=$(show rk356x)
has "$o" "CHARSIU_NPU=1" runner-rk356x
for k in CHARSIU_NPU_QUANT CHARSIU_NPU_W4V CHARSIU_WCACHE CHARSIU_NPU_KMAX CHARSIU_NPU3588_CORES; do
	hasnt "$o" "$k=" runner-rk356x
done
# the control: the RK3576 still gets its int4 settings
o=$(show rk3576)
has "$o" "CHARSIU_NPU_W4V=1" runner-rk3576
# no NPU device: no NPU settings at all, as on every chip
o=$(CHARSIU_CONFIG="$T/c.ini" CHARSIU_SOC=rk356x CHARSIU_ACCEL_DEV="$T/noaccel" \
	CHARSIU_RUN_BIN=/bin/true sh "$SCR/charsiu-runner" --show 2>&1)
hasnt "$o" "CHARSIU_NPU=1" runner-rk356x-noaccel
echo "ok  charsiu-runner: CHARSIU_NPU=1 alone on rk356x"

# ---- the installer, rehearsed ------------------------------------------------
# THE INSTALLER STOPS ON ANYTHING BUT aarch64, before the kernel step, and the
# Scripts workflow runs on x86_64. `make test` runs on an arm64 runner and
# takes this half there; elsewhere it is skipped, and says so.
if [ "$(uname -m)" != aarch64 ]; then
	echo "skip the installer rehearsals: it runs on aarch64 only, this is $(uname -m) (make test has them)"
	[ "$FAIL" = 0 ] && echo "rk356x_user: ok (without the installer)"
	exit "$FAIL"
fi
# --no-build --no-model --no-demo: only the kernel step and the checks around
# it matter here. stdin is empty, so any question would be answered by the
# plain-mode default; the assertions make sure none is asked.
inst() { _r=$1; shift
	CHARSIU_PLAIN=1 CHARSIU_SOC_ROOT=$_r CHARSIU_ACCEL_DEV=${ACC:-$_r/dev/accel/accel0} \
	CHARSIU_BOOTDIR="$T/noboot" timeout 120 \
	sh "$SCR/charsiu-install.sh" --dry-run "$@" </dev/null 2>&1 || true; }
kr=$(uname -r)

# 1. a stock kernel's dtb: no NPU node at all
r="$T/i66"; machine "$r" rk3566
o=$(inst "$r" --no-build --no-model --no-demo)
# a rehearsal that stopped early fails every line below: show why, once
case "$o" in *"This board: RK3566"*) ;; *) printf '%s\n' "$o" | head -40 | sed 's/^/    | /' ;; esac
has "$o" "This board: RK3566" install-nonode
has "$o" "Mainline has none for the RK3566/RK3568 yet" install-nonode
has "$o" "needs rocket with fixes that are not upstream" install-nonode
has "$o" "https://github.com/gahingwoo/charsiu/releases/tag/kernel-preview-1" install-nonode
has "$o" "charsiu runs on the CPU until then" install-nonode
hasnt "$o" "Fetch Armbian's edge kernel" install-nonode
hasnt "$o" "and offer one if not" install-nonode
hasnt "$o" "rknpu" install-nonode
# --kernel asks for the kernel step alone: still nothing to offer
o=$(inst "$r" --kernel)
has "$o" "kernel-preview-1" install-kernel
has "$o" "Armbian's edge kernel carries them from 7.3.9" install-kernel
hasnt "$o" "Fetch Armbian's edge kernel" install-kernel
hasnt "$o" "No extlinux.conf" install-kernel

# 2. the node there and enabled, a mainline rocket that does not know the chip
r="$T/i68"; machine "$r" rk3568; npu_node "$r" okay
mkdir -p "$r/lib/modules/$kr"
echo "kernel/drivers/accel/rocket/rocket.ko:" > "$r/lib/modules/$kr/modules.dep"
echo "alias of:N*T*Crockchip,rk3588-rknn-coreC* rocket" > "$r/lib/modules/$kr/modules.alias"
o=$(inst "$r" --no-build --no-model --no-demo)
has "$o" "This board: RK3568" install-mainline
has "$o" "has no RK3566/RK3568" install-mainline
has "$o" "kernel-preview-1" install-mainline
has "$o" "Armbian's edge kernel carries them from 7.3.9" install-mainline
hasnt "$o" "modprobe rocket" install-mainline
hasnt "$o" "Fetch Armbian's edge kernel" install-mainline

# 3. the same with a rocket that knows it (the fork's), only not loaded
echo "alias of:N*T*Crockchip,rk3568-rknn-coreC* rocket" >> "$r/lib/modules/$kr/modules.alias"
o=$(inst "$r" --no-build --no-model --no-demo)
has "$o" "built for this kernel but not loaded" install-unloaded
has "$o" "modprobe rocket" install-unloaded
hasnt "$o" "has no RK3566/RK3568" install-unloaded

# 4. the node there but disabled
r="$T/i66off"; machine "$r" rk3566; npu_node "$r" disabled
o=$(inst "$r" --no-build --no-model --no-demo)
has "$o" "leaves it" install-disabled
hasnt "$o" "Fetch Armbian's edge kernel" install-disabled

# 5. an NPU that works: what it does here, and the clock left to the governor
r="$T/i66ok"; machine "$r" rk3566; npu_node "$r" okay
mkdir -p "$r/dev/accel" "$r/sys/class/devfreq/fde40000.npu"; : > "$r/dev/accel/accel0"
o=$(inst "$r" --no-build --no-model --no-demo)
has "$o" "so this kernel already drives the NPU" install-ok
has "$o" "the RK3566 NPU runs the prompt in fp16; decode stays on the CPU" install-ok
has "$o" "the NPU clock is left to its governor" install-ok
hasnt "$o" "kernel-preview-1" install-ok
echo "ok  charsiu-install.sh: the RK356x kernel note, no kernel offered, the four ways the NPU is missing, and a working one"

[ "$FAIL" = 0 ] && echo "rk356x_user: ok"
exit "$FAIL"

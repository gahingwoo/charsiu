#!/bin/sh
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# charsiu-doctor against a made-up RK3576, RK3588, RK3566 and RK3568
# (CHARSIU_SOC_ROOT), so
# every check that reads /sys, /proc or /dev is exercised on the desk, and a
# check that stops looking fails here instead of reporting a board healthy.
#
# Asserts the line each state should produce, both ways where it can: the
# DVFS min_freq the render group cannot write, then can; the NPU IRQ on the
# wrong cluster for each SoC; ondemand at the kernel's defaults; a CPU capped
# below its maximum; a zone near its passive trip. The RK356x: one core, the
# prompt-only NPU, its devfreq left to the governor, a mainline rocket that
# does not know the chip.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
DOC="$HERE/../scripts/charsiu-doctor"
T=$(mktemp -d); [ -n "${KEEP:-}" ] || trap 'rm -rf "$T"' EXIT; [ -n "${KEEP:-}" ] && echo "kept $T"
FAIL=0

if [ "$(id -u)" = 0 ]; then
	echo "doctor_fake_root: skipped as root (permission checks always pass)"
	exit 0
fi

w() { mkdir -p "$(dirname "$1")"; printf '%s\n' "$2" > "$1"; }

# mk ROOT SOC: a machine with SOC's cores bound, IRQs on cpu0, a 4+4 CPU
# with ondemand at the kernel's defaults on the big policy, the big policy
# capped, one zone 2 C below its passive trip.
mk() {
	r=$1; soc=$2
	case "$soc" in
	rk3576) cores="27700000.npu 27708000.npu"; lo=2016000; hi=2208000 ;;
	rk3588) cores="fdab0000.npu fdac0000.npu fdad0000.npu"; lo=1800000; hi=2256000 ;;
	# one cluster of four A55s: lo = hi, and only cpu0-3 are written below
	rk3566) cores="fde40000.npu"; lo=1800000; hi=1800000 ;;
	rk3568) cores="fde40000.npu"; lo=1992000; hi=1992000 ;;
	esac
	case "$soc" in
	rk356*) printf 'rockchip,rk3568-rknn-core\0' > "$T/compat"
		mkdir -p "$r/proc/device-tree"
		printf 'lckfb,tspi\0rockchip,%s\0' "$soc" > "$r/proc/device-tree/compatible" ;;
	*)	printf 'rockchip,%s-rknn-core\0' "$soc" > "$T/compat" ;;
	esac
	irq=100
	: > "$T/int"
	for c in $cores; do
		mkdir -p "$r/sys/bus/platform/drivers/rocket/$c/of_node" \
			 "$r/sys/bus/platform/devices/$c/driver"
		cp "$T/compat" "$r/sys/bus/platform/drivers/rocket/$c/of_node/compatible"
		printf '%s:  5 0 0 0 0 0 0 0  GICv3 142 Level  %s\n' "$irq" "$c" >> "$T/int"
		w "$r/proc/irq/$irq/effective_affinity_list" 0
		irq=$((irq + 1))
	done
	mkdir -p "$r/proc"; cp "$T/int" "$r/proc/interrupts"
	mkdir -p "$r/dev/accel"; : > "$r/dev/accel/accel0"
	: > "$r/dev/cpu_dma_latency"; chmod 000 "$r/dev/cpu_dma_latency"
	ncpu="0 1 2 3 4 5 6 7"; case "$soc" in rk356*) ncpu="0 1 2 3" ;; esac
	for i in $ncpu; do
		f=$lo; [ $i -ge 4 ] && f=$hi
		w "$r/sys/devices/system/cpu/cpu$i/cpufreq/cpuinfo_max_freq" $f
	done
	P="$r/sys/devices/system/cpu/cpufreq"
	w "$P/policy0/scaling_governor" performance
	w "$P/policy0/cpuinfo_max_freq" $lo; w "$P/policy0/scaling_max_freq" $lo
	case "$soc" in rk356*) ;; *)
	w "$P/policy4/scaling_governor" ondemand
	w "$P/policy4/ondemand/up_threshold" 95
	w "$P/policy4/cpuinfo_max_freq" $hi; w "$P/policy4/scaling_max_freq" 1416000 ;;
	esac
	Z="$r/sys/class/thermal/thermal_zone0"
	w "$Z/type" bigcore0-thermal; w "$Z/temp" 83000
	w "$Z/trip_point_0_type" passive; w "$Z/trip_point_0_temp" 85000
	w "$r/proc/meminfo" "MemAvailable:   3000000 kB"
	if [ "$soc" = rk3588 ]; then
		D="$r/sys/class/devfreq/fdab0000.npu"
		w "$D/governor" simple_ondemand
		w "$D/max_freq" 1000000000; w "$D/min_freq" 300000000
		w "$D/available_frequencies" "300000000 600000000 1000000000"
		chmod 444 "$D/min_freq"
	fi
	# the OPP overlay's 200-700 MHz, at the governor's choice
	case "$soc" in rk356*)
		D="$r/sys/class/devfreq/fde40000.npu"
		w "$D/governor" simple_ondemand
		w "$D/max_freq" 700000000; w "$D/min_freq" 200000000
		w "$D/available_frequencies" "200000000 300000000 400000000 600000000 700000000" ;;
	esac
}

run() { CHARSIU_SOC_ROOT=$1 CHARSIU_CONFIG="$T/none.ini" CHARSIU_ACCEL_DEV= \
	${DOCSH:-sh} "$DOC" 2>&1 || true; }
has() {
	if printf '%s\n' "$1" | grep -qF -- "$2"; then :; else
		echo "FAIL [$3]: no line with: $2"; FAIL=1; fi
}
hasnt() {
	if printf '%s\n' "$1" | grep -qF -- "$2"; then
		echo "FAIL [$3]: unexpected line with: $2"; FAIL=1; fi
}

# --- RK3588 ---------------------------------------------------------------
mk "$T/88" rk3588
o=$(run "$T/88")
has "$o" "the SoC is an RK3588" rk3588
has "$o" "all 3 NPU cores are bound" rk3588
has "$o" "NPU DVFS is present" rk3588
has "$o" "cannot write the NPU's min_freq" rk3588
has "$o" "install 61-charsiu-npu-devfreq.rules" rk3588
has "$o" "NPU interrupts on a little core" rk3588
has "$o" "63-charsiu-npu-irq.rules" rk3588
has "$o" "udevadm trigger --action=bind --sysname-match='fda?0000.npu'" rk3588
has "$o" "cannot open /dev/cpu_dma_latency" rk3588
has "$o" "install 60-charsiu-cpu-dma-latency.rules" rk3588
has "$o" "policy4: ondemand at the kernel's defaults" rk3588
has "$o" "policy4 is capped at 1416 MHz of 2256" rk3588
has "$o" "near its thermal limit: bigcore0-thermal 83 C" rk3588
has "$o" "policy0: governor performance" rk3588

# the rule installed but not applied, then the file writable
mkdir -p "$T/88/etc/udev/rules.d"; : > "$T/88/etc/udev/rules.d/61-charsiu-npu-devfreq.rules"
o=$(run "$T/88")
has "$o" "the rule is installed but has not been applied" rk3588-rule
chmod 644 "$T/88/sys/class/devfreq/fdab0000.npu/min_freq"
w "$T/88/proc/irq/100/effective_affinity_list" 7
w "$T/88/proc/irq/101/effective_affinity_list" 4-7
w "$T/88/proc/irq/102/effective_affinity_list" 6
o=$(run "$T/88")
has "$o" "charsiu can hold the NPU clock at max" rk3588-fixed
has "$o" "NPU interrupts on a big core" rk3588-fixed
hasnt "$o" "cannot write the NPU's min_freq" rk3588-fixed

# the two A76 clusters binned apart (policy4 2256 MHz, policy6 2304): both
# are big, measured against the A55s of policy0, not against each other
for i in 6 7; do w "$T/88/sys/devices/system/cpu/cpu$i/cpufreq/cpuinfo_max_freq" 2304000; done
P="$T/88/sys/devices/system/cpu/cpufreq"
w "$P/policy6/scaling_governor" performance
w "$P/policy6/cpuinfo_max_freq" 2304000; w "$P/policy6/scaling_max_freq" 2304000
w "$T/88/proc/irq/100/effective_affinity_list" 4
w "$T/88/proc/irq/101/effective_affinity_list" 5
w "$T/88/proc/irq/102/effective_affinity_list" 6
o=$(run "$T/88")
has "$o" "3 CPU clusters; big cores are CPUs 4,5,6,7; charsiu pins to the fastest, CPUs 6,7 at 2304 MHz" rk3588-a76-binned
has "$o" "NPU interrupts on a big core (irq:cpu 100:4, 101:5, 102:6)" rk3588-a76-binned
hasnt "$o" "NPU interrupts on a little core" rk3588-a76-binned
hasnt "$o" "may land on either cluster" rk3588-a76-binned
w "$T/88/proc/irq/100/effective_affinity_list" 0
o=$(run "$T/88")
has "$o" "NPU interrupts on a little core" rk3588-a76-binned-cpu0
for i in 6 7; do w "$T/88/sys/devices/system/cpu/cpu$i/cpufreq/cpuinfo_max_freq" 2256000; done
rm -rf "$P/policy6"

# no DVFS at all: mainline
rm -rf "$T/88/sys/class/devfreq"
o=$(run "$T/88")
has "$o" "the NPU has no devfreq" rk3588-mainline

# --- RK3576 ---------------------------------------------------------------
mk "$T/76" rk3576
o=$(run "$T/76")
has "$o" "the SoC is an RK3576" rk3576
has "$o" "all 2 NPU cores are bound" rk3576
has "$o" "NPU interrupts on a little core, where they measured best" rk3576
hasnt "$o" "devfreq" rk3576
hasnt "$o" "IOMMU attached" rk3576
w "$T/76/proc/irq/100/effective_affinity_list" 7
o=$(run "$T/76")
has "$o" "NPU interrupts on a big core" rk3576-moved
has "$o" "echo 0 | sudo tee /proc/irq/\$i/smp_affinity_list" rk3576-moved
# one IRQ whose list covers both clusters is said as that, not as "a big core"
w "$T/76/proc/irq/100/effective_affinity_list" 0-7
o=$(run "$T/76")
has "$o" "NPU interrupts may land on either cluster" rk3576-span
hasnt "$o" "NPU interrupts on a big core" rk3576-span
w "$T/76/proc/irq/100/effective_affinity_list" 7
# one core gone
rm -rf "$T/76/sys/bus/platform/devices/27708000.npu"
o=$(run "$T/76")
has "$o" "only 1 of the 2 NPU cores are bound" rk3576-onecore

# --- RK3576, rocket built but not loaded ----------------------------------
# a rocket without the RK3576 series (no rk3576-rknn-core in modules.alias)
# is not a modprobe away: the same rule as the installer's npu_why
r="$T/76k"; kr=$(uname -r)
mkdir -p "$r/proc/device-tree"
printf 'radxa,rock-4d\0rockchip,rk3576\0' > "$r/proc/device-tree/compatible"
w "$r/lib/modules/$kr/modules.dep" "kernel/drivers/accel/rocket/rocket.ko:"
w "$r/lib/modules/$kr/modules.alias" "alias of:N*T*Crockchip,rk3588-rknn-coreC* rocket"
o=$(run "$r")
has "$o" "the SoC is an RK3576" rk3576-norocket
has "$o" "has no RK3576 support" rk3576-norocket
has "$o" "charsiu-install.sh --kernel" rk3576-norocket
hasnt "$o" "sudo modprobe rocket" rk3576-norocket
# the same kernel with the series: one modprobe is the fix
printf 'alias of:N*T*Crockchip,rk3576-rknn-coreC* rocket\n' >> "$r/lib/modules/$kr/modules.alias"
o=$(run "$r")
has "$o" "sudo modprobe rocket" rk3576-rocket-unloaded
hasnt "$o" "has no RK3576 support" rk3576-rocket-unloaded

# --- RK3566 and RK3568 ------------------------------------------------------
for soc in rk3566 rk3568; do
	SN=$(echo "$soc" | tr a-z A-Z)
	mk "$T/$soc" "$soc"
	o=$(run "$T/$soc")
	has "$o" "the SoC is an $SN: one NPU core runs the prompt in fp16, decode stays on the CPU" "$soc"
	has "$o" "the NPU core is bound (fde40000.npu)" "$soc"
	has "$o" "charsiu leaves this clock to the governor on an $SN" "$soc"
	has "$o" "echo 700000000 | sudo tee $T/$soc/sys/class/devfreq/fde40000.npu/min_freq" "$soc"
	has "$o" "one CPU cluster" "$soc"
	# no RK3588/RK3576 advice: the clock hold, cpu_dma_latency, the IRQs
	# and the min_freq rule are not this backend's
	hasnt "$o" "cannot write the NPU's min_freq" "$soc"
	hasnt "$o" "cpu_dma_latency" "$soc"
	hasnt "$o" "NPU interrupts" "$soc"
	hasnt "$o" "not an RK3576" "$soc"
	# the int32 output this chip lacks is the backend's business, not a user's
	hasnt "$o" "int32" "$soc"
	# held at max by hand: said as that, with no command
	w "$T/$soc/sys/class/devfreq/fde40000.npu/min_freq" 700000000
	o=$(run "$T/$soc")
	has "$o" "NPU DVFS is present and held at its maximum, 700 MHz" "$soc-held"
	hasnt "$o" "sudo tee $T/$soc/sys/class/devfreq" "$soc-held"
	# no OPP overlay
	rm -rf "$T/$soc/sys/class/devfreq"
	o=$(run "$T/$soc")
	has "$o" "the NPU has no devfreq here" "$soc-noopp"
	# no rocket core bound: the chip is still told by the machine's compatible
	rm -rf "$T/$soc/sys/bus/platform/drivers/rocket"
	rm -rf "$T/$soc/sys/bus/platform/devices/fde40000.npu/driver"
	o=$(run "$T/$soc")
	has "$o" "the SoC is an $SN" "$soc-unbound"
	has "$o" "fde40000.npu exists but has no driver bound" "$soc-unbound"
	has "$o" "no NPU core is bound to rocket" "$soc-unbound"
done

# --- RK3566, a stock kernel -------------------------------------------------
# mainline rocket has no rk3568-rknn-core, so no /dev/accel, and the fix is
# the fork branch, not a modprobe and not charsiu-install.sh --kernel
r="$T/66k"; kr=$(uname -r)
mkdir -p "$r/proc/device-tree"
printf 'lckfb,tspi\0rockchip,rk3566\0' > "$r/proc/device-tree/compatible"
w "$r/lib/modules/$kr/modules.dep" "kernel/drivers/accel/rocket/rocket.ko:"
w "$r/lib/modules/$kr/modules.alias" "alias of:N*T*Crockchip,rk3588-rknn-coreC* rocket"
o=$(run "$r")
has "$o" "the SoC is an RK3566" rk3566-stock
has "$o" "has no RK3566/RK3568 support (mainline has none)" rk3566-stock
has "$o" "rk356x-npu-1m branch of github.com/gahingwoo/build" rk3566-stock
hasnt "$o" "sudo modprobe rocket" rk3566-stock
hasnt "$o" "charsiu-install.sh --kernel" rk3566-stock
hasnt "$o" "charsiu-install.sh offers one" rk3566-stock
hasnt "$o" "NPU DVFS" rk3566-stock
# a rocket that knows the chip (the fork's), not loaded: one modprobe
printf 'alias of:N*T*Crockchip,rk3568-rknn-coreC* rocket\n' >> "$r/lib/modules/$kr/modules.alias"
o=$(run "$r")
has "$o" "sudo modprobe rocket" rk3566-rocket-unloaded
hasnt "$o" "has no RK3566/RK3568 support" rk3566-rocket-unloaded

# --- -q hides a fix whose line it hid --------------------------------------
o=$(CHARSIU_SOC_ROOT="$T/76" CHARSIU_CONFIG="$T/none.ini" ${DOCSH:-sh} "$DOC" -q 2>&1 || true)
hasnt "$o" "[INFO]" quiet
hasnt "$o" "echo 0 | sudo tee" quiet

[ "$FAIL" = 0 ] && echo "doctor_fake_root: ok (RK3576, RK3588, RK3566 and RK3568 fake roots)"
exit "$FAIL"

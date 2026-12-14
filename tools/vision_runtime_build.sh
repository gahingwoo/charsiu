#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# Build the vision runtime that `charsiu pull mobilenet-v1` fetches, on an
# aarch64 Linux machine (natively; nothing here cross compiles):
#
#   sh tools/vision_runtime_build.sh OUTDIR [WORKDIR]
#
# OUTDIR receives, with a SHA256SUMS over them:
#
#   libtensorflowlite_c.so   TensorFlow Lite's C API with XNNPACK (Apache-2.0)
#   libteflon-rk3588.so      Mesa's Teflon delegate, upstream rocket (MIT)
#   libteflon-rk3576.so      the same from the RK3576 branch (MIT)
#   libteflon-rk356x.so      the same from the RK3566/RK3568 branch (MIT)
#   libdrm.so.2              the build machine's libdrm, which the delegates
#                            were linked against (MIT)
#   LICENSES                 the licence texts and where each piece came from
#
# WHY THREE TEFLONS. The rocket driver for the RK3588 is in Mesa; the RK3576
# and the RK3566/RK3568 changes are branches that are not merged, and each is
# tested only on its own SoC. One library per SoC keeps a change for one chip
# from reaching the other two untested. charsiu_classify loads the one that
# names this board's SoC.
#
# Sources, each a git URL and a commit (override any of them):
#   TF_VERSION     2.18.1 (TensorFlow's tensorflow/lite/c CMake build)
#   MESA_RK3588    upstream Mesa main, 99abc485 (2026-12-12)
#   MESA_RK3576    gahingwoo/mesa-rk3576 branch rk3576-dwtail, 244e40f6
#                  (rk3576-vision plus the MobileNet V2 fixes and the RK3576
#                  element-wise add; that repository's CI builds the same
#                  library with these options, teflon-arm64.yml)
#   MESA_RK356X    gahingwoo/mesa-rk3576 branch rk356x-teflon, 85b2fa4d
#   <NAME>_SRC     a local git checkout to take that commit from instead of
#                  cloning (git archive, so the checkout is not touched)
#   STEPS          any of: tflite rk3588 rk3576 rk356x pack (default: all)
#   JOBS           parallel jobs (default 4); MESON (default: meson)
#
# Needs: cmake, ninja, meson >= 1.4, python3 with mako and pyyaml, gcc/g++,
# libdrm headers, curl, git. Takes about an hour and ~3 GB of WORKDIR on a
# six core aarch64 machine; set CLEAN=1 to delete each tree once it is built.
set -eu

OUT=${1:?usage: vision_runtime_build.sh OUTDIR [WORKDIR]}
WORK=${2:-$OUT.work}
JOBS=${JOBS:-4}
MESON=${MESON:-meson}
TF_VERSION=${TF_VERSION:-2.18.1}
MESA_RK3588=${MESA_RK3588:-"https://gitlab.freedesktop.org/mesa/mesa.git 99abc485322f68b1d94ce46b6fb950154f083d66"}
MESA_RK3576=${MESA_RK3576:-"https://github.com/gahingwoo/mesa-rk3576.git 244e40f64c6f608e5f170ec50e595f604fd48cc0"}
MESA_RK356X=${MESA_RK356X:-"https://github.com/gahingwoo/mesa-rk3576.git 85b2fa4d317ad0dff7a8d0fc41760f8b2eff1892"}
STEPS=${STEPS:-"tflite rk3588 rk3576 rk356x pack"}
step() { case " $STEPS " in *" $1 "*) return 0 ;; esac; return 1; }

[ "$(uname -m)" = aarch64 ] || { echo "vision_runtime_build: build this on aarch64" >&2; exit 2; }
mkdir -p "$OUT" "$WORK"
OUT=$(cd "$OUT" && pwd); WORK=$(cd "$WORK" && pwd)

# --- TensorFlow Lite ------------------------------------------------------
#
# The build directory is mapped out of __FILE__, which TensorFlow Lite's
# error messages print, so the library does not carry this machine's paths.
# KleidiAI off: TensorFlow 2.18.1 pins a GitLab archive of it whose hash no
# longer matches what GitLab serves, and XNNPACK runs without it.
tflite() {
	src="$WORK/tensorflow-$TF_VERSION"
	if [ ! -d "$src" ]; then
		curl -sSfL "https://github.com/tensorflow/tensorflow/archive/refs/tags/v$TF_VERSION.tar.gz" \
			| tar -xz -C "$WORK"
	fi
	b="$WORK/tflite-build"
	cmake -S "$src/tensorflow/lite/c" -B "$b" -DCMAKE_BUILD_TYPE=Release \
		-DTFLITE_ENABLE_XNNPACK=ON -DXNNPACK_ENABLE_KLEIDIAI=OFF \
		-DTFLITE_ENABLE_GPU=OFF -DTFLITE_ENABLE_NNAPI=OFF -DTFLITE_ENABLE_RUY=ON \
		-DTFLITE_ENABLE_INSTALL=OFF \
		-DCMAKE_C_FLAGS="-ffile-prefix-map=$WORK/=" \
		-DCMAKE_CXX_FLAGS="-ffile-prefix-map=$WORK/=" >"$WORK/tflite-cmake.log" 2>&1
	# Two jobs whatever JOBS says: some of these C++ files take well over a
	# gigabyte each to compile, and four at once ran out of 5 GB.
	cmake --build "$b" --target tensorflowlite_c -j"${TFLITE_JOBS:-2}" >"$WORK/tflite-build.log" 2>&1
	cp "$b/libtensorflowlite_c.so" "$OUT/libtensorflowlite_c.so"
	strip --strip-unneeded "$OUT/libtensorflowlite_c.so"
	cp "$src/LICENSE" "$WORK/LICENSE.tensorflow"
	# and the notices of what CMake fetched and built into it
	: >"$WORK/LICENSE.tflite-deps"
	for d in abseil-cpp cpuinfo eigen farmhash fft2d flatbuffers FP16-source \
		 FXdiv-source gemmlowp ml_dtypes psimd-source pthreadpool-source ruy xnnpack; do
		for f in "$b/$d"/LICENSE* "$b/$d"/COPYING* "$b/$d"/readme.txt; do
			[ -f "$f" ] || continue
			printf '\n---- %s (%s) ----\n\n' "${d%-source}" "${f##*/}" >>"$WORK/LICENSE.tflite-deps"
			cat "$f" >>"$WORK/LICENSE.tflite-deps"
		done
	done
	echo "libtensorflowlite_c.so  TensorFlow v$TF_VERSION, tensorflow/lite/c, XNNPACK on" >"$WORK/sources.tflite"
	[ "${CLEAN:-0}" = 1 ] && rm -rf "$b" "$src"
	return 0
}

# --- Mesa Teflon, one SoC -------------------------------------------------
#
# Only the rocket driver and Teflon; no GL, no LLVM, no expat (xmlconfig off),
# so the library needs libdrm, libc and libm and nothing else.
teflon() {
	soc=$1; spec=$2; local_src=$3
	url=${spec% *}; rev=${spec#* }
	src="$WORK/mesa-$soc"
	rm -rf "$src"; mkdir -p "$src"
	if [ -n "$local_src" ]; then
		git -C "$local_src" archive "$rev" | tar -x -C "$src"
		commit=$(git -C "$local_src" rev-parse "$rev")
	else
		git -C "$src" init -q
		git -C "$src" fetch -q --depth 1 "$url" "$rev"
		git -C "$src" checkout -q FETCH_HEAD
		commit=$(git -C "$src" rev-parse HEAD)
	fi
	b="$WORK/mesa-$soc-build"
	rm -rf "$b"
	"$MESON" setup "$b" "$src" -Dbuildtype=release -Db_ndebug=true \
		-Dgallium-drivers=rocket -Dvulkan-drivers= -Dteflon=true \
		-Dplatforms= -Dglx=disabled -Degl=disabled -Dgbm=disabled \
		-Dgles1=disabled -Dgles2=disabled -Dopengl=false -Dllvm=disabled \
		-Dzstd=disabled -Dxmlconfig=disabled -Dexpat=disabled \
		-Dvalgrind=disabled -Dlibunwind=disabled -Dlmsensors=disabled \
		>"$WORK/mesa-$soc-setup.log" 2>&1
	ninja -C "$b" -j"$JOBS" src/gallium/targets/teflon/libteflon.so \
		>"$WORK/mesa-$soc-build.log" 2>&1
	cp "$b/src/gallium/targets/teflon/libteflon.so" "$OUT/libteflon-$soc.so"
	strip --strip-unneeded "$OUT/libteflon-$soc.so"
	cp "$src/docs/license.rst" "$WORK/LICENSE.mesa"
	echo "libteflon-$soc.so  Mesa $url $commit" >"$WORK/sources.$soc"
	[ "${CLEAN:-0}" = 1 ] && rm -rf "$b" "$src"
	return 0
}

step tflite && tflite
step rk3588 && teflon rk3588 "$MESA_RK3588" "${MESA_RK3588_SRC:-}"
step rk3576 && teflon rk3576 "$MESA_RK3576" "${MESA_RK3576_SRC:-}"
step rk356x && teflon rk356x "$MESA_RK356X" "${MESA_RK356X_SRC:-}"
step pack || exit 0

drm=$(ldconfig -p | awk '/libdrm\.so\.2 .*aarch64/ { print $NF; exit }')
[ -n "$drm" ] || { echo "vision_runtime_build: no libdrm.so.2 on this machine" >&2; exit 1; }
cp -L "$drm" "$OUT/libdrm.so.2"
# the build machine's packaged notice for it (Debian and Ubuntu install one)
cp /usr/share/doc/libdrm2/copyright "$WORK/LICENSE.libdrm" 2>/dev/null \
	|| echo "libdrm: MIT licence, https://gitlab.freedesktop.org/mesa/drm" >"$WORK/LICENSE.libdrm"
echo "libdrm.so.2  libdrm $(pkg-config --modversion libdrm 2>/dev/null || echo '?'), from this build machine" >"$WORK/sources.drm"

{
	echo "charsiu vision runtime"
	echo
	echo "What each file is and where it was built from:"
	echo
	cat "$WORK/sources.tflite" "$WORK/sources.rk3588" "$WORK/sources.rk3576" \
		"$WORK/sources.rk356x" "$WORK/sources.drm"
	echo
	echo "Mesa (libteflon-*.so) and libdrm are under the MIT licence."
	echo "TensorFlow Lite (libtensorflowlite_c.so) is under the Apache License"
	echo "2.0; the libraries built into it (XNNPACK, cpuinfo, pthreadpool, FP16,"
	echo "FXdiv, psimd, ruy, abseil, flatbuffers, Eigen, gemmlowp, farmhash,"
	echo "fft2d, ml_dtypes) are under the licences that follow theirs."
	echo
	echo "==== Mesa ===================================================="
	cat "$WORK/LICENSE.mesa"
	echo
	echo "==== libdrm (MIT) ============================================"
	cat "$WORK/LICENSE.libdrm"
	echo
	echo "==== TensorFlow (Apache License 2.0) ========================="
	cat "$WORK/LICENSE.tensorflow"
	echo
	echo "==== built into libtensorflowlite_c.so ======================="
	cat "$WORK/LICENSE.tflite-deps"
} >"$OUT/LICENSES"

(cd "$OUT" && sha256sum libtensorflowlite_c.so libteflon-rk3588.so \
	libteflon-rk3576.so libteflon-rk356x.so libdrm.so.2 LICENSES >SHA256SUMS)
cat "$OUT/SHA256SUMS"
ls -l "$OUT"

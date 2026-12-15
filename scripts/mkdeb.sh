#!/bin/sh
# Build charsiu_<version>_arm64.deb from this tree.
#
#   sh scripts/mkdeb.sh [release|stable|dev]   (default stable; output in build/deb/)
#
# release packages a tagged release and refuses a tree that is not exactly on
# a vX.Y.Z tag. A .deb is updated with apt whichever it was built from.
#
# THE PACKAGE IS WHAT THE INSTALLER INSTALLS. The file list lives in one place,
# charsiu-install.sh, and drifted twice when it lived in two (see the probe
# list there). So this builds the tree, lets the installer lay it out under a
# staging --prefix, and wraps that. A .deb and a `curl | sh` install of the
# same commit hold the same files.
#
# THE glibc IT NEEDS IS THE ONE IT WAS BUILT AGAINST. Built on Ubuntu 24.04 the
# binaries ask for GLIBC_2.38 and will not start on Debian bookworm (2.36).
# The release workflow builds in debian:bookworm for that reason; the
# Depends line below is computed from the binaries, so a package built
# somewhere newer says so instead of failing at run time.
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
CHANNEL=${1:-stable}
case "$CHANNEL" in release|stable|dev) ;; *) echo "usage: $0 [release|stable|dev]" >&2; exit 2 ;; esac
command -v dpkg-deb >/dev/null || { echo "mkdeb: dpkg-deb is needed" >&2; exit 1; }

cd "$ROOT"

# vX.Y.Z on this commit is the version; otherwise a snapshot that sorts below
# the first release and in date order among snapshots.
# --tags --match 'v[0-9]*': actions/checkout re-creates the tag it builds as a
# LIGHTWEIGHT tag, which plain describe skips, so v0.3.0's package recorded
# v0.2.0-402-g... and `charsiu update release` read it as v0.2.0.
commit=$(git describe --tags --match 'v[0-9]*' --always --dirty --abbrev=12 2>/dev/null \
	|| cat .charsiu-commit 2>/dev/null || echo unknown)
tag=$(git describe --tags --exact-match --match 'v[0-9]*' 2>/dev/null || true)
if [ "$CHANNEL" = release ] && ! printf '%s\n' "$tag" | grep -qE '^v[0-9]+\.[0-9]+\.[0-9]+$'; then
	echo "mkdeb: release packages a tagged release, and this tree is not on a vX.Y.Z tag (${commit})" >&2
	exit 2
fi
if [ -n "$tag" ]; then
	VER=${tag#v}
else
	# The commit's own time, so two snapshots of one day still order, and the
	# same commit gives the same version wherever it is packaged.
	when=$(TZ=UTC git log -1 --date=format-local:%Y%m%d%H%M%S --format=%cd 2>/dev/null \
		|| date -u +%Y%m%d%H%M%S)
	VER="0.0~git$when.$(printf '%s' "$commit" | tr -c '0-9a-z\n' '.')"
fi
[ "$CHANNEL" = dev ] && VER="$VER+dev"

make -j"$(nproc 2>/dev/null || echo 2)" all
[ "$CHANNEL" = dev ] && make -j"$(nproc 2>/dev/null || echo 2)" build/charsiu_run_scalar

OUT="$ROOT/build/deb"
STAGE="$OUT/stage"
rm -rf "${STAGE:?}"
mkdir -p "$STAGE/root" "$OUT"

# The installer's own checks run at the end of an install and want an NPU;
# on a build machine they report CRITICAL and that is expected. Its exit
# status is what matters here.
if ! sh scripts/charsiu-install.sh --prefix "$STAGE/root" --no-kernel \
	--no-model --no-demo --no-build --yes "--$CHANNEL" \
	> "$OUT/install.log" 2>&1 </dev/null; then
	echo "mkdeb: the installer failed; see $OUT/install.log" >&2
	exit 1
fi

PKG="$STAGE/root"
mkdir -p "$PKG/opt/charsiu/models" "$PKG/DEBIAN"
# The builder's umask is not the package's. Installed as root:root, a group
# write bit would let any member of group root edit the runtime.
chmod -R u+rwX,go+rX,go-w "$PKG"

# Highest GLIBC_x.y any shipped binary asks for.
glibc=$(find "$PKG" -type f -perm -u+x -exec sh -c \
	'objdump -T "$1" 2>/dev/null | grep -o "GLIBC_[0-9.]*"' _ {} \; \
	| sed 's/GLIBC_//' | sort -t. -k1,1n -k2,2n -k3,3n -u | tail -1)
[ -n "$glibc" ] || { echo "mkdeb: no GLIBC version found in the binaries" >&2; exit 1; }

size=$(du -sk "$PKG" | cut -f1)
# WHICH CHIPS, FROM THE TREE, not from a sentence written once: the RK3588
# backend is on dev before stable, and a stable package that named it would
# install on an RK3588 and run on the CPU.
if [ -f src/npu3588.c ]; then
	CHIPS="RK3576 and RK3588 NPUs"
	KNEED="a kernel with the rocket NPU driver (mainline for RK3588; for\n RK3576, Armbian's edge kernel carries the series)"
else
	CHIPS="RK3576 NPU"
	KNEED="a kernel with RK3576 NPU support (Armbian's edge kernel carries\n the series)"
fi
# the RK3566/RK3568 the same way, and its kernel need said with it: the rocket
# fixes it needs are on one fork branch, in no distribution's kernel
if [ -f src/npu356x.c ] && [ -f src/npu3588.c ]; then
	CHIPS="RK3576, RK3588 and RK3566/RK3568 NPUs"
	KNEED="$KNEED;\n the RK3566/RK3568 NPU needs rocket fixes that are not upstream\n (armbian/build#11860; preview kernel: github.com/gahingwoo/charsiu,\n release kernel-preview-1), and runs on the CPU without them"
fi
cat > "$PKG/DEBIAN/control" <<EOF
Package: charsiu
Version: $VER
Architecture: arm64
Maintainer: Jiaxing Hu <gahing@gahingwoo.com>
Installed-Size: $size
Depends: libc6 (>= $glibc)
Recommends: curl | wget, whiptail
Section: utils
Priority: optional
Homepage: https://github.com/gahingwoo/charsiu
Description: open LLM runtime for the Rockchip $CHIPS
 Runs GGUF language models on the Rockchip $CHIPS through the
 mainline rocket driver (/dev/accel), with no vendor runtime in the path.
 It needs $(printf "$KNEED"),
 and the user in group render. Models are not included; fetch one with
 "charsiu pull".
 .
 Built from commit $commit, channel $CHANNEL.
EOF
printf '/etc/charsiu/config.ini\n' > "$PKG/DEBIAN/conffiles"
# A .deb does not run the installer, so apply the udev rules it ships now
# rather than at the next boot.
#
# AND SAY WHO CANNOT OPEN THE NPU. /dev/accel is root and group render; a
# package cannot know which user it is for and has no business adding anyone
# to a group, but under `sudo apt install` SUDO_USER is that user, and a line
# here is the difference between the NPU and a silent CPU run.
cat > "$PKG/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
if [ "$1" = configure ] && command -v udevadm >/dev/null 2>&1; then
	udevadm control --reload || true
	udevadm trigger --sysname-match=cpu_dma_latency || true
	udevadm trigger --subsystem-match=devfreq || true
	udevadm trigger --subsystem-match=cpu || true
	udevadm trigger --action=bind --sysname-match='fda?0000.npu' || true
fi
if [ "$1" = configure ] && [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
	case " $(id -nG "$SUDO_USER" 2>/dev/null) " in
	*" render "*) ;;
	*) echo "charsiu: $SUDO_USER is not in group render, so charsiu runs on the CPU for $SUDO_USER." >&2
	   echo "charsiu: to fix it:  sudo usermod -aG render $SUDO_USER   (then log in again)" >&2 ;;
	esac
fi
EOF
chmod 0755 "$PKG/DEBIAN/postinst"
# dpkg removes the rules files; tell udev now, not at the next boot
cat > "$PKG/DEBIAN/postrm" <<'EOF'
#!/bin/sh
set -e
if { [ "$1" = remove ] || [ "$1" = purge ]; } && command -v udevadm >/dev/null 2>&1; then
	udevadm control --reload || true
fi
EOF
chmod 0755 "$PKG/DEBIAN/postrm"
(cd "$PKG" && find . -path ./DEBIAN -prune -o -type f -print \
	| sed 's|^\./||' | sort | xargs md5sum) > "$PKG/DEBIAN/md5sums"

DEB="$OUT/charsiu_${VER}_arm64.deb"
dpkg-deb --root-owner-group -Zxz --build "$PKG" "$DEB" >/dev/null
echo "$DEB"
echo "  commit $commit, channel $CHANNEL, needs glibc >= $glibc, $(ls "$PKG/usr/bin" | wc -l) commands"

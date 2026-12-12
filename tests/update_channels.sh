#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# The three update channels, against a git repository on this disk: nothing
# leaves the machine. A made-up charsiu origin has tags v0.2.0 (from before
# the release channel), v0.9.0, v0.10.0 and v1.0.0-rc1, a stable branch and
# a dev branch, and an installer that only prints what it was handed.
#
#   newest_release   the highest vX.Y.Z (v0.10.0, not v0.9.0, not the -rc)
#   charsiu update release   moves the tree to the tag, names it in
#                    git describe, remembers the channel, hands over
#                    --channel release; a plain update stays on release;
#                    stable goes back to the branch
#   a release from before the channel is installed with a note; no release
#                    at all changes nothing and says so
#   the installer's bootstrap: --release and --channel release fetch the tag
#                    and hand over --channel release (which v0.2.0's
#                    installer knows, and --release it does not); with no
#                    channel named it takes release only when the newest
#                    release is past v0.2.0, and stable otherwise
set -u

HERE=$(cd "$(dirname "$0")/.." && pwd)
SCR="$HERE/scripts"
command -v git >/dev/null 2>&1 || { echo "update_channels: no git here, skipped"; exit 0; }
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
fail=0
ok()  { printf '  ok   %s\n' "$*"; }
bad() { printf '  FAIL %s\n' "$*"; fail=$((fail + 1)); }

G() { git -C "$T/origin" -c user.name=t -c user.email=t@t -c commit.gpgsign=false -c tag.gpgsign=false "$@"; }
mkdir -p "$T/origin/scripts"
G init -q -b stable
cat > "$T/origin/scripts/charsiu-install.sh" <<'EOF'
#!/bin/sh
echo "INSTALLER $*"
echo "DESCRIBE $(git -C "$(dirname "$0")/.." describe --tags --always 2>/dev/null || cat "$(dirname "$0")/../.charsiu-commit")"
EOF
# v0.2.0's library predates the release channel
echo '# an old library' > "$T/origin/scripts/charsiu-lib.sh"
: > "$T/origin/Makefile"
G add -A; G commit -q -m one; G tag v0.2.0
cp "$SCR/charsiu-lib.sh" "$T/origin/scripts/charsiu-lib.sh"
G add -A; G commit -q -m two; G tag -a -m v0.9.0 v0.9.0
echo 3 > "$T/origin/three"; G add -A; G commit -q -m three; G tag -a -m v0.10.0 v0.10.0
echo 4 > "$T/origin/four"; G add -A; G commit -q -m four
G checkout -q -b dev
echo 5 > "$T/origin/five"; G add -A; G commit -q -m five; G tag v1.0.0-rc1
G checkout -q stable
REL=$(G rev-parse 'v0.10.0^{commit}')
STABLE=$(G rev-parse stable)

export CHARSIU_SRC_REPO="file://$T/origin" CHARSIU_SOC=other
mkdir -p "$T/home/.charsiu"
printf '[update]\nchannel = stable\n' > "$T/home/.charsiu/config.ini"

# ---- newest_release
r=$(sh -c '. "$1"; newest_release' _ "$SCR/charsiu-lib.sh")
[ "$r" = v0.10.0 ] && ok "newest_release is v0.10.0 (numbers, not text; no -rc)" || bad "newest_release: '$r'"

# ---- charsiu update
git clone -q --depth 1 --branch stable "file://$T/origin" "$T/src"
up() {
	env HOME="$T/home" CHARSIU_HOME="$T/home/.charsiu" CHARSIU_CONFIG="$T/home/.charsiu/config.ini" \
		CHARSIU_SRC="$T/src" CHARSIU_LIB="$SCR" sh "$SCR/charsiu-update" "$@" 2>&1
}
o=$(up release); rc=$?
[ "$rc" = 0 ] || bad "update release rc=$rc: $o"
case "$o" in *"INSTALLER --no-kernel --no-model --channel release"*) ok "update release hands over --channel release" ;;
*) bad "update release handed over: $o" ;; esac
[ "$(git -C "$T/src" rev-parse HEAD)" = "$REL" ] && ok "the tree is at v0.10.0" || bad "the tree is at $(git -C "$T/src" describe --tags --always)"
case "$o" in *"DESCRIBE v0.10.0"*) ok "git describe names the release" ;; *) bad "describe: $o" ;; esac
grep -q '^channel = release' "$T/home/.charsiu/config.ini" && ok "the channel is remembered" || bad "config: $(cat "$T/home/.charsiu/config.ini")"
case "$o" in *predates*) bad "a release that knows the channel got the note" ;; *) ok "no note for a release that knows the channel" ;; esac

o=$(up); rc=$?
case "$o" in *"--channel release"*) ok "a plain update stays on release" ;; *) bad "plain update: $o" ;; esac

o=$(up stable); rc=$?
[ "$(git -C "$T/src" rev-parse HEAD)" = "$STABLE" ] && ok "update stable goes back to the branch head" || bad "stable: $o"
[ "$(git -C "$T/src" rev-parse --abbrev-ref HEAD)" = stable ] && ok "on the stable branch" || bad "branch $(git -C "$T/src" rev-parse --abbrev-ref HEAD)"

printf '[update]\nchannel = nightly\n' > "$T/home/.charsiu/config.ini"
o=$(up); rc=$?
[ "$rc" != 0 ] && case "$o" in *"release, stable or dev"*) true ;; *) false ;; esac \
	&& ok "a configured channel that does not exist names the three" || bad "unknown channel rc=$rc: $o"
printf '[update]\nchannel = stable\n' > "$T/home/.charsiu/config.ini"

# a release from before the channel: installed, with the note
G tag -d v0.9.0 >/dev/null; G tag -d v0.10.0 >/dev/null
o=$(up release); rc=$?
case "$o" in *"DESCRIBE v0.2.0"*) ok "v0.2.0 is installed when it is the newest" ;; *) bad "old release: $o" ;; esac
case "$o" in *"predates the release channel"*) ok "and says it predates the channel" ;; *) bad "no note: $o" ;; esac

# no release at all: nothing moves
G tag -d v0.2.0 >/dev/null
before=$(git -C "$T/src" rev-parse HEAD)
printf '[update]\nchannel = stable\n' > "$T/home/.charsiu/config.ini"
o=$(up release); rc=$?
# ... not even the channel: saved before the lookup, it stuck on release
grep -q 'channel = stable' "$T/home/.charsiu/config.ini" \
	&& ok "no release: the channel stays stable" \
	|| bad "no release saved the channel: $(cat "$T/home/.charsiu/config.ini")"
[ "$rc" != 0 ] && [ "$(git -C "$T/src" rev-parse HEAD)" = "$before" ] && case "$o" in *"no release found"*) true ;; *) false ;; esac \
	&& ok "no release: rc $rc, nothing changed, said so" || bad "no release rc=$rc: $o"
G tag v0.2.0 "$(G rev-list --max-parents=0 HEAD)"

# ---- the installer's bootstrap, run from a directory with no tree beside it
mkdir -p "$T/boot/x"; cp "$SCR/charsiu-install.sh" "$T/boot/x/"
boot() {
	_d=$1; shift
	if command -v setsid >/dev/null 2>&1; then _ss="setsid -w"; else _ss=; fi
	env HOME="$T/home" CHARSIU_DIR="$T/$_d" CHARSIU_PLAIN=1 TERM=dumb \
		$_ss sh "$T/boot/x/charsiu-install.sh" "$@" </dev/null 2>&1
}
# only v0.2.0 is tagged now: no channel named means stable
o=$(boot b1 --yes)
case "$o" in *"channel stable (stable)"*) ok "bootstrap, no channel, only v0.2.0: stable" ;; *) bad "bootstrap default: $o" ;; esac
case "$o" in *"INSTALLER --yes"*) case "$o" in *"--channel release"*) bad "default handed over release" ;; *) ok "and hands over no channel" ;; esac ;;
*) bad "bootstrap handover: $o" ;; esac
# --release on v0.2.0: fetched, handed over as --channel release
o=$(boot b2 --yes --release)
case "$o" in *"INSTALLER --yes --channel release"*) ok "bootstrap --release hands over --channel release" ;; *) bad "bootstrap --release: $o" ;; esac
case "$o" in *"DESCRIBE v0.2.0"*) ok "from the v0.2.0 tag" ;; *) bad "bootstrap --release tree: $o" ;; esac
# a release past v0.2.0 makes release the default
G tag -a -m v0.10.0 v0.10.0 "$REL"
o=$(boot b3 --yes)
case "$o" in *"channel release (v0.10.0)"*) ok "bootstrap, no channel, v0.10.0 out: release" ;; *) bad "bootstrap default with v0.10.0: $o" ;; esac
case "$o" in *"INSTALLER --yes --channel release"*) ok "and hands over --channel release" ;; *) bad "handover: $o" ;; esac
case "$o" in *"DESCRIBE v0.10.0"*) ok "from the v0.10.0 tag" ;; *) bad "tree: $o" ;; esac
# --channel dev and --stable are taken as asked
o=$(boot b4 --yes --channel dev)
case "$o" in *"channel dev (dev)"*) ok "bootstrap --channel dev" ;; *) bad "bootstrap dev: $o" ;; esac
# an existing checkout moves from a branch to the tag and back
o=$(boot b4 --yes --channel release)
[ "$(git -C "$T/b4" rev-parse HEAD)" = "$REL" ] && ok "an existing checkout moves to the tag" || bad "b4 at $(git -C "$T/b4" describe --tags --always)"
o=$(boot b4 --yes --stable)
[ "$(git -C "$T/b4" rev-parse HEAD)" = "$STABLE" ] && ok "and back to stable" || bad "b4 back: $o"

[ "$fail" = 0 ] && { echo "update_channels: all passed"; exit 0; }
echo "update_channels: $fail failed"
exit 1

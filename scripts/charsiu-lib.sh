# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# charsiu-lib.sh: the two things every command needs, written once.
#
# WHY THIS FILE EXISTS. Reading a key out of the ini and finding a binary
# were written out again in nearly every script: eight copies of the first and
# seven of the second. Three of the bugs found on the board were a fix applied
# to one copy and not the others -- `charsiu list` reporting every model as "?"
# because its own search predated --prefix, `charsiu serve` dying on a config
# that named a model that was gone because the fallback only landed in the
# runner. A helper with seven copies is not a helper.
#
# Sourced, never run. Nothing here prints or exits.

CHARSIU_HOME="${CHARSIU_HOME:-$HOME/.charsiu}"
CHARSIU_SYS_LIB=/opt/charsiu
CHARSIU_SYS_MODELS=/opt/charsiu/models
CHARSIU_SYS_CONF="${CHARSIU_SYS_CONF:-/etc/charsiu/config.ini}"

# --- the config -----------------------------------------------------------
#
# WHERE TO READ AND WHERE TO WRITE ARE NOT THE SAME QUESTION, and collapsing
# them is what made the setup screen say "now: (unset)" on a board whose config
# was fine: /etc is not writable by an ordinary user, so the NAME was replaced
# by one in $HOME that did not exist yet.

# charsiu_conf: the config to read. The first that exists, user before system.
charsiu_conf() {
	if [ -n "${CHARSIU_CONFIG:-}" ]; then echo "$CHARSIU_CONFIG"; return; fi
	for c in "$CHARSIU_HOME/config.ini" "$CHARSIU_SYS_CONF"; do
		[ -f "$c" ] && { echo "$c"; return; }
	done
	echo "$CHARSIU_HOME/config.ini"      # where one would be created
}

# charsiu_conf_w: the config to write, seeded from the readable one when the
# readable one cannot be written. Echoes the path; empty if nothing is possible.
charsiu_conf_w() {
	_r=$(charsiu_conf)
	if [ -w "$_r" ] || { [ ! -e "$_r" ] && [ -w "$(dirname "$_r")" ]; }; then
		echo "$_r"; return
	fi
	_u="$CHARSIU_HOME/config.ini"
	if [ ! -f "$_u" ] && [ -f "$_r" ]; then
		mkdir -p "$CHARSIU_HOME" 2>/dev/null && cp "$_r" "$_u" 2>/dev/null || true
	fi
	[ -f "$_u" ] || mkdir -p "$CHARSIU_HOME" 2>/dev/null || true
	echo "$_u"
}

# ini_get SECTION KEY [FILE]. Strips inline comments, tolerates a hand-edited
# file, and says nothing when the file is not there.
ini_get() {
	_f="${3:-${CONF:-$(charsiu_conf)}}"
	[ -f "$_f" ] || return 0
	awk -v s="$1" -v k="$2" '
		/^[ \t]*\[.*\][ \t]*$/ { h=$0; sub(/^[ \t]*\[/,"",h); sub(/\][ \t]*$/,"",h); t=(h==s); next }
		t { if (match($0,/^[ \t]*[^=]*=/)) { n=substr($0,1,RLENGTH-1); gsub(/^[ \t]+|[ \t]+$/,"",n);
		    if (n==k) { v=substr($0,RLENGTH+1); sub(/[ \t]#.*$/,"",v); gsub(/^[ \t]+|[ \t]+$/,"",v); print v; exit } } }
	' "$_f" 2>/dev/null || true
}

# --- update channels ------------------------------------------------------
#
# THREE CHANNELS, and only one place says what each is (this one; the
# installer's bootstrap has a copy of release_max and newest_release because
# it runs before this file exists on the machine):
#   release  the newest tagged release, vX.Y.Z, installed from the tag
#   stable   the head of the stable branch
#   dev      the head of the dev branch, with the board probes
#
# A RELEASE IS A TAG OF THE FORM vX.Y.Z, nothing else: no -rc, no suffix.
# The newest is the highest version, compared as numbers (v0.10.0 is newer
# than v0.9.0), not the tag made last and not the one GitHub lists first.

# release_max: read tag names (or refs/tags/NAME lines) on stdin, print the
# highest vX.Y.Z, or nothing.
release_max() {
	awk '{ t = $NF; sub(/^refs\/tags\//, "", t); sub(/\^\{\}$/, "", t) }
	     t ~ /^v[0-9]+\.[0-9]+\.[0-9]+$/ {
		split(substr(t, 2), p, ".")
		k = sprintf("%09d.%09d.%09d", p[1], p[2], p[3])
		if (best == "" || k > best) { best = k; bt = t }
	     }
	     END { if (bt != "") print bt }'
}

# release_newer A B: true when release tag A is a higher version than B.
release_newer() {
	[ "$(printf '%s\n%s\n' "$1" "$2" | release_max)" = "$1" ] && [ "$1" != "$2" ]
}

# newest_release: the newest release tag of CHARSIU_SRC_REPO, or nothing
# (offline, no git and no curl, or no release yet). One request: git
# ls-remote when there is git, else GitHub's tag list. Nothing is sent but
# the request itself.
newest_release() {
	_rr=${CHARSIU_SRC_REPO:-https://github.com/gahingwoo/charsiu}
	if command -v git >/dev/null 2>&1; then
		git ls-remote --tags --refs "$_rr" 'v*' 2>/dev/null | release_max
		return 0
	fi
	case "$_rr" in
	https://github.com/*)
		_sl=${_rr#https://github.com/}; _sl=${_sl%.git}
		_api=${CHARSIU_UPDATE_API:-https://api.github.com/repos/$_sl}
		{ curl -fsSL --max-time 15 "$_api/tags?per_page=100" 2>/dev/null \
		  || wget -qO- -T 15 "$_api/tags?per_page=100" 2>/dev/null; } \
		| tr ',{' '\n\n' | sed -n 's/.*"name"[[:space:]]*:[[:space:]]*"\(v[^"]*\)".*/\1/p' | release_max ;;
	esac
	return 0
}

# installed_release FILE: the release a COMMIT file's `git describe` names
# (v0.2.0 for v0.2.0 itself and for v0.2.0-5-gabc, a tree past it), or
# nothing for a dirty or unknown tree.
installed_release() {
	[ -r "$1" ] || return 0
	_ir=$(head -1 "$1")
	case "$_ir" in *-dirty|unknown|"") return 0 ;; esac
	printf '%s\n' "$_ir" | sed -n 's/^\(v[0-9][0-9]*\.[0-9][0-9]*\.[0-9][0-9]*\)\(-[0-9][0-9]*-g[0-9a-f]*\)\{0,1\}$/\1/p'
}

# --- finding what was installed -------------------------------------------
#
# FIVE PLACES, IN THIS ORDER, AND EVERY COMMAND USES THE SAME FIVE. From
# $PREFIX/usr/bin the staged /opt is TWO levels up, not one; getting that wrong
# is why a --prefix install reported its own binaries missing.
find_bin() {
	for _c in ${CHARSIU_LIB:+"$CHARSIU_LIB/$1"} \
		  "${CHARSIU_HERE:-.}/$1" \
		  "${CHARSIU_HERE:-.}/../build/$1" \
		  "${CHARSIU_HERE:-.}/../../opt/charsiu/$1" \
		  "$CHARSIU_SYS_LIB/$1"; do
		[ -x "$_c" ] && { echo "$_c"; return 0; }
	done
	command -v "$1" 2>/dev/null || true
}

# need_bin NAME: find_bin, but a miss is fatal and says which one.
#
# find_bin RETURNS EMPTY ON A MISS AND THAT CONTRACT HAS TO STAY -- several
# callers test it with [ -n "$X" ] and take a different path. What must not
# stay is `exec "$(find_bin X)"`, which on a miss execs the empty string and
# the shell reports
#
#     /usr/bin/charsiu: exec: line 131: : Permission denied
#
# naming neither the missing program nor the one that wanted it. That is what
# a board with charsiu-runner not installed actually printed. Twelve exec
# sites in the front door had it.
need_bin() {
	_n=$(find_bin "$1")
	[ -n "$_n" ] || {
		echo "${0##*/}: cannot find '$1'." >&2
		echo "  looked in: \$CHARSIU_LIB, beside this script, ../build," >&2
		echo "             ../../opt/charsiu, \$CHARSIU_SYS_LIB, and \$PATH" >&2
		echo "  install the dev channel, or set CHARSIU_LIB to where it is." >&2
		exit 127
	}
	echo "$_n"
}

# file_bytes FILE: the size, without reading the file.
#
# NOT `wc -c`. Two of these scripts chose wc over stat on purpose, with the
# comment "busybox is often built without the stat applet and `stat -c%s ||
# echo 0` then reports every model as 0 MB". The reasoning was right and the
# conclusion was backwards: BUSYBOX wc -c READS THE WHOLE FILE. GNU coreutils
# fstats it and answers in three syscalls; busybox counts bytes, and measured
# here that is 532831 read() calls and 1.55 seconds for one 2.2 GB model with
# the page cache already warm. On a card it is tens of seconds, per model, and
# it is why charsiu-config's model picker got slow after a `charsiu pull`.
#
# So try stat, and fall back to ls -ln rather than to wc. ls is in every shell
# environment there is, its fifth field is the size whatever the file is
# called, and it never opens the file.
# THROUGH A SYMLINK (-L): a models directory of links to a shared store is
# common, and `charsiu list` printed 0M for every one of them because it
# sized the link, a few bytes, and not the file.
file_bytes() {
	[ -f "$1" ] || { echo 0; return; }
	_sz=$(stat -L -c %s "$1" 2>/dev/null) || _sz=""
	case "$_sz" in
	''|*[!0-9]*) _sz=$(ls -lnL "$1" 2>/dev/null | awk 'NR==1 {print $5}') ;;
	esac
	case "$_sz" in
	''|*[!0-9]*) _sz=0 ;;
	esac
	echo "$_sz"
}

# --- models ---------------------------------------------------------------

# model_dirs: every directory to look in, user first, each at most once.
#
# THE SAME DIRECTORY TWICE LISTS EVERY MODEL TWICE, and that is the normal
# case rather than a corner one: the installer and charsiu-serve both set
# CHARSIU_MODELS to /opt/charsiu/models, which is exactly the system directory.
model_dirs() {
	_seen=""
	for _d in "${CHARSIU_MODELS:-$CHARSIU_HOME/models}" "$CHARSIU_SYS_MODELS"; do
		[ -d "$_d" ] || continue
		case " $_seen " in *" $_d "*) continue ;; esac
		_seen="$_seen $_d"
		echo "$_d"
	done
}

# all_models: every gguf that can be seen, user directory first.
all_models() {
	model_dirs | while IFS= read -r _d; do
		for _f in "$_d"/*.gguf; do [ -f "$_f" ] && echo "$_f"; done
	done
	return 0
}

# resolve_model NAME: a path, a bare name, or a name without .gguf.
# ALWAYS RETURNS 0. Under set -e an assignment from a failing command
# substitution kills the caller, so a lookup that finds nothing must not be a
# failure -- it is an empty answer.
# A FILE FOUND FROM THE CURRENT DIRECTORY COMES BACK AS A FULL PATH. A
# config of `path = a.gguf` read from inside the models directory resolved to
# the bare "a.gguf", which then compared unequal to the same file listed as
# /opt/charsiu/models/a.gguf: `charsiu list` dropped its mark, and `charsiu
# show` said "charsiu runs a.gguf; for this one: charsiu run a.gguf".
resolve_model() {
	if [ -f "$1" ]; then
		case "$1" in
		/*) echo "$1" ;;
		*)  _rd=$(cd "$(dirname "$1")" 2>/dev/null && pwd) \
			&& echo "$_rd/$(basename "$1")" || echo "$1" ;;
		esac
		return 0
	fi
	model_dirs | while IFS= read -r _d; do
		for _c in "$_d/$1" "$_d/$1.gguf"; do
			if [ -f "$_c" ]; then echo "$_c"; break 2; fi
		done
	done | head -1
	return 0
}

# current_model: what the config names, or empty.
current_model() { ini_get model path; }

# active_model: the file a bare `charsiu` would run, or empty.
#
# NOT THE SAME AS current_model. The config may name a bare file name, which
# resolve_model finds in the model directories, or a file that is gone, in
# which case charsiu-runner falls back to the only model on disk. `charsiu
# list` compared the raw config string against full paths and so marked no
# model at all on a config that said `path = Qwen3-0.6B-Q4_0.gguf`. This is
# the runner's rule, minus CHARSIU_MODEL and minus its messages.
active_model() {
	_am=$(current_model)
	[ -n "$_am" ] && _am=$(resolve_model "$_am")
	if [ -z "$_am" ] && [ "$(all_models | wc -l)" -eq 1 ]; then
		_am=$(all_models | head -1)
	fi
	echo "$_am"
}

# board_ram_mb: MemTotal in MiB, or empty. CHARSIU_RAM_MB overrides (tests).
board_ram_mb() {
	if [ -n "${CHARSIU_RAM_MB:-}" ]; then echo "$CHARSIU_RAM_MB"; return; fi
	awk '/^MemTotal:/ {print int($2/1024)}' /proc/meminfo 2>/dev/null || true
}

# mb_human N: 92M, 1.3G. One decimal is all a download size needs.
mb_human() {
	if [ "$1" -ge 1024 ]; then
		awk -v m="$1" 'BEGIN { printf "%.1fG\n", m / 1024 }'
	else
		echo "${1}M"
	fi
}

# AN EXPORTED VARIABLE WINS OVER THE CONFIG FILE, and it did not.
#
# Callers build a list of NAME=VALUE for `env`, and an assignment there is put
# in FRONT of the inherited environment -- so a caller who exported one of these names had it
# overwritten without a word. A board round ran
#
#   CHARSIU_NPU_MAXN=262144 charsiu run gemma-3-1b-it-Q4_0.gguf
#
# to route gemma3's 262144 wide output head, got the config default of 131072
# instead, and the head stayed on the CPU costing 44% of every token. Nothing
# in the log said which number had been used, so the round measured the change
# it was already measuring.
#
# The config file is the default; the environment is the override. That is the
# order every other tool uses, and --show now names anything it deferred to.
#
# Appends to the caller's $E, and names what it skipped in $INHERITED.
# The SoC, as src/device.c's charsiu_soc_detect reads it: the compatible of a
# core bound to rocket, else the machine's; CHARSIU_SOC overrides and
# CHARSIU_SOC_ROOT is the test hook. Prints rk3576, rk3588, rk356x, other or
# nothing. The RK3566 and the RK3568 are one NPU (one core, the compatible
# rockchip,rk3568-rknn-core on both) and one backend, so one name.
charsiu_soc() {
	if [ -n "${CHARSIU_SOC:-}" ]; then echo "$CHARSIU_SOC"; return; fi
	_r="${CHARSIU_SOC_ROOT:-}"
	for _c in "$_r"/sys/bus/platform/drivers/rocket/*/of_node/compatible; do
		[ -r "$_c" ] || continue
		_s=$(tr '\0' '\n' < "$_c" | sed -n 's/^rockchip,\(rk35[0-9]*\)-rknn-core$/\1/p' | head -1)
		case "$_s" in rk3576|rk3588) ;; rk3566|rk3568) _s=rk356x ;; *) _s=other ;; esac
		echo "$_s"; return
	done
	[ -r "$_r/proc/device-tree/compatible" ] || return 0
	for _e in $(tr '\0' ' ' < "$_r/proc/device-tree/compatible"); do
		case "$_e" in
		rockchip,rk3576) echo rk3576; return ;;
		rockchip,rk3588|rockchip,rk3588s) echo rk3588; return ;;
		rockchip,rk3566|rockchip,rk3568) echo rk356x; return ;;
		esac
	done
	echo other
}

# charsiu_soc_label [SOC]: the chip as a person names it. rk356x is told apart
# by the machine's compatible (RK3566 or RK3568); with no device tree to read
# (CHARSIU_SOC=rk356x on the desk) it is both names. Empty for anything else.
charsiu_soc_label() {
	case "${1-$(charsiu_soc)}" in
	rk3576) echo RK3576 ;;
	rk3588) echo RK3588 ;;
	rk356x)
		_l=
		if [ -r "${CHARSIU_SOC_ROOT:-}/proc/device-tree/compatible" ]; then
			for _e in $(tr '\0' ' ' < "${CHARSIU_SOC_ROOT:-}/proc/device-tree/compatible"); do
				case "$_e" in
				rockchip,rk3566) _l=RK3566; break ;;
				rockchip,rk3568) _l=RK3568; break ;;
				esac
			done
		fi
		echo "${_l:-RK3566/RK3568}" ;;
	esac
}

# small_q4_rk3576 MODEL [SOC]: true when MODEL is a Q4_0 file of a model under
# 1B parameters and the SoC is an RK3576.
#
# THAT COMBINATION DOES NOT CHAT. The RK3576 runs int4, and a Q4_0 file is
# rounded twice: Qwen3-0.6B from its Q4_0 file loops or turns to gibberish,
# greedy and sampled alike, while the same model from its Q8_0 file answers.
# "Under 1B" is counted from the shapes charsiu_run --info prints (embedding
# plus every layer's attention and three FFN matrices), and the line is drawn
# at 0.95B so a model sold as 1B (gemma3-1b, 1.00B by this count) is not in it:
# only the 0.6B has been seen to fail. Quiet and false when charsiu_run is
# not there to ask.
small_q4_rk3576() {
	_ss=${2:-$(charsiu_soc)}
	[ "$_ss" = rk3576 ] || return 1
	_sr=$(find_bin charsiu_run)
	[ -n "$_sr" ] && [ -f "$1" ] || return 1
	"$_sr" "$1" --info 2>/dev/null | awk '
		$1 == "n_embd"  { e = $2 }
		$1 == "n_layer" { l = $2 }
		$1 == "n_head"  { h = $2; kv = $4; sub(/,/, "", kv); hd = $6; sub(/\)/, "", hd) }
		$1 == "n_ff"    { f = $2 }
		$1 == "n_vocab" { v = $2 }
		$1 == "attn_q[0]" { t = $2 }
		END {
			if (!e || !l || !v || t != "q4_0") exit 1
			if (!hd) hd = e / (h ? h : 1)
			p = v * e + l * (e * hd * (h + 2 * kv) + h * hd * e + 3 * e * f)
			exit !(p < 950000000)
		}'
}

# run_mode: who does the work, auto | npu | both | cpu, one word on stdout.
#
# THE ORDER, nearest to the person first: `charsiu --mode X` (which exports
# CHARSIU_MODE), an exported CHARSIU_MODE, then config.ini, where [npu]
# enable = no is the off switch and wins over [npu] mode. What a mode means on
# each chip is src/mode.c's; it only fills in knobs nobody has set, so an
# exported CHARSIU_NPU, CHARSIU_NPU3588_CPU_FRAC or an [extra] line wins over
# any mode for the thing it controls.
run_mode() {
	_rm=${CHARSIU_MODE:-}
	if [ -z "$_rm" ]; then
		case "$(ini_get npu enable)" in no|0|false|off) echo cpu; return ;; esac
		_rm=$(ini_get npu mode)
	fi
	case "$_rm" in
	auto|npu|both|cpu) echo "$_rm" ;;
	"") echo auto ;;
	*)  echo "charsiu: mode '$_rm' is not auto, npu, both or cpu; using auto" >&2
	    echo auto ;;
	esac
}

env_default() {
	eval "_set=\${$1+yes}"
	if [ "${_set:-}" = yes ]; then
		INHERITED="$INHERITED $1"
	else
		E="$E $1=$2"
	fi
}

# INI: read, and write IN PLACE. Present -> replace where it is. Absent -> append
# to the END OF ITS OWN SECTION, creating the section if there is none.
#
# A naive `sed -i "s/^key =.*/key = $v/"` silently does NOTHING when the key
# is missing, and corrupts the file when the value contains / or &. The value is
# passed to awk as a VARIABLE, never interpolated into a pattern.
# ---------------------------------------------------------------------------

ini_set() {
	sec=$1; key=$2; val=$3
	[ -f "$CONF" ] || { mkdir -p "$(dirname "$CONF")" && : > "$CONF"; }
	t="${CONF}.tmp.$$"
	awk -v s="$sec" -v k="$key" -v v="$val" '
	function flush_pending() {
		if (in_sec && !done) { print k " = " v; done = 1 }
	}
	/^[ \t]*\[.*\][ \t]*$/ {
		# leaving a section: if it was ours and the key never appeared,
		# append it at the end of that section rather than the file.
		flush_pending()
		h = $0; sub(/^[ \t]*\[/,"",h); sub(/\][ \t]*$/,"",h)
		in_sec = (h == s); if (in_sec) seen_sec = 1
		print; next
	}
	{
		if (in_sec && !done && match($0, /^[ \t]*[^=]*=/)) {
			n = substr($0, 1, RLENGTH-1); gsub(/^[ \t]+|[ \t]+$/,"",n)
			if (n == k) { print k " = " v; done = 1; next }
		}
		print
	}
	END {
		flush_pending()
		if (!seen_sec) { print ""; print "[" s "]"; print k " = " v }
	}' "$CONF" > "$t" && mv "$t" "$CONF"
}

#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#
# The home screen, the setup and the settings, driven in plain mode with the
# answers on stdin, under every shell found here (dash, busybox ash, bash).
#
# WHAT IT HOLDS STILL. A bare `charsiu` with no terminal must stay a
# conversation on stdin (scripts and the board harness run it that way);
# `charsiu chat` and `charsiu config get|set` must work with no dialog at all;
# the setup must choose the only model by itself and mark itself done; the
# doctor page must put a failure's fix on the first screen; a setting written
# from the screens must land in config.ini with its comments intact.
#
# Nothing here loads a model: charsiu_check, charsiu-runner and charsiu-doctor
# are stand-ins in a temporary CHARSIU_LIB, so this runs anywhere in a second.
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
SCR="$HERE/../scripts"
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
fail=0
ok()  { printf '  ok   %s\n' "$*"; }
bad() { printf '  FAIL %s\n' "$*"; fail=$((fail + 1)); }

# --- the stand-ins ---------------------------------------------------------
LIB="$T/lib"; mkdir -p "$LIB"
ln -s "$SCR/charsiu-lib.sh" "$LIB/charsiu-lib.sh"
ln -s "$SCR/charsiu-tui.sh" "$LIB/charsiu-tui.sh"
for s in charsiu charsiu-config; do ln -s "$SCR/$s" "$LIB/$s"; done
cat > "$LIB/charsiu_check" <<'EOF'
#!/bin/sh
[ "$1" = -q ] && shift
case "$1" in
*whisper*) echo "WHISPER $1"; exit 3 ;;
*.gguf)    echo "OK llama Fake"; exit 0 ;;
*)         echo "NOT-A-GGUF $1"; exit 1 ;;
esac
EOF
cat > "$LIB/charsiu-runner" <<'EOF'
#!/bin/sh
echo "RUNNER model=${CHARSIU_MODEL:-} args=$*"
EOF
cat > "$LIB/charsiu-doctor" <<'EOF'
#!/bin/sh
echo "the hardware"
echo "  [FAIL] /dev/accel/accel0 is missing, so the rocket driver did not bind"
echo "  [WARN] charsiu_vision is NOT installed, so a picture or a clip has nothing to run it"
echo "  [WARN] charsiu_clip is NOT installed, so a picture or a clip has nothing to run it"
exit 1
EOF
chmod +x "$LIB/charsiu_check" "$LIB/charsiu-runner" "$LIB/charsiu-doctor"

fresh() {   # a home with one model and the shipped config (placeholder path)
	rm -rf "$T/home"; mkdir -p "$T/home/.charsiu/models"
	: > "$T/home/.charsiu/models/Tiny-Q4_0.gguf"
	cp "$HERE/../etc/config.ini" "$T/home/.charsiu/config.ini"
}
run() {   # run SHELL SCRIPT ARGS... with the test environment, stdin as given
	_sh=$1; shift
	env -i PATH="$PATH" HOME="$T/home" CHARSIU_HOME="$T/home/.charsiu" \
		CHARSIU_LIB="$LIB" CHARSIU_PLAIN=1 CHARSIU_ACCEL_DEV="$T/no-accel" \
		CHARSIU_SOC=rk3576 TERM=dumb ${ASK_START:+CHARSIU_SETUP_ASK_START=1} \
		$_sh "$LIB/$@"
}

SHELLS=""
for s in dash "busybox ash" bash; do
	set -- $s
	command -v "$1" >/dev/null 2>&1 && SHELLS="$SHELLS|$s"
done
SHELLS=${SHELLS#|}

IFS='|'
for SH in $SHELLS; do
	unset IFS
	echo "under $SH"

	# 1. get / set, and the file keeps its comments
	fresh
	o=$(run "$SH" charsiu-config set run.context 2048 </dev/null 2>&1)
	[ "$o" = "run.context = 2048" ] && ok "set prints what it set" || bad "set said: $o"
	o=$(run "$SH" charsiu-config get run.context </dev/null)
	[ "$o" = 2048 ] && ok "get reads it back" || bad "get said: $o"
	grep -q 'MEASURED, round 379' "$T/home/.charsiu/config.ini" \
		&& ok "comments survive a set" || bad "a set lost the comments"
	run "$SH" charsiu-config get nosuchkey </dev/null >/dev/null 2>&1
	[ $? = 2 ] && ok "a key without a section is refused" || bad "a bad key was accepted"
	run "$SH" charsiu-config get run.nosuch </dev/null >/dev/null 2>&1
	[ $? = 1 ] && ok "an unset key exits 1" || bad "an unset key did not exit 1"
	run "$SH" charsiu-config get </dev/null | grep -q '^npu.enable = yes$' \
		&& ok "get with no key lists section.key = value" || bad "get lists nothing useful"
	# a get against a system config this user cannot write reads it and
	# writes nothing: no copy appears in ~/.charsiu to hide later edits
	if [ "$(id -u)" != 0 ]; then
		rm -rf "$T/home" "$T/sys"; mkdir -p "$T/home" "$T/sys"
		printf '[run]\ncontext = 1536\n' > "$T/sys/config.ini"
		chmod 444 "$T/sys/config.ini"; chmod 555 "$T/sys"
		o=$(env -i PATH="$PATH" HOME="$T/home" CHARSIU_HOME="$T/home/.charsiu" \
			CHARSIU_LIB="$LIB" CHARSIU_PLAIN=1 CHARSIU_SYS_CONF="$T/sys/config.ini" \
			TERM=dumb $SH "$LIB/charsiu-config" get run.context </dev/null)
		[ "$o" = 1536 ] && ok "get reads a read-only system config" || bad "system get said: $o"
		[ ! -e "$T/home/.charsiu/config.ini" ] && ok "and a get writes nothing" \
			|| bad "a get copied the system config into ~/.charsiu"
		chmod 755 "$T/sys"; fresh
	fi
	o=$(run "$SH" charsiu config get run.threads </dev/null)
	[ "$o" = 4 ] && ok "charsiu config reaches it" || bad "charsiu config get said: $o"

	# 2. the front door: no terminal is still a conversation on stdin
	o=$(run "$SH" charsiu </dev/null 2>&1)
	case "$o" in *RUNNER*) bad "a placeholder config went to the runner: $o" ;; *) ;; esac
	run "$SH" charsiu-config set model.path "$T/home/.charsiu/models/Tiny-Q4_0.gguf" >/dev/null </dev/null
	o=$(run "$SH" charsiu </dev/null 2>&1)
	case "$o" in RUNNER*) ok "bare charsiu with no terminal runs the conversation" ;;
	*) bad "bare charsiu with no terminal said: $o" ;; esac
	o=$(run "$SH" charsiu chat </dev/null 2>&1)
	case "$o" in RUNNER*) ok "charsiu chat runs the conversation" ;; *) bad "charsiu chat said: $o" ;; esac

	# 3. the home screen in plain mode: state first, then the list, q leaves
	o=$(printf 'q\n' | run "$SH" charsiu-config 2>&1); rc=$?
	[ "$rc" = 0 ] && ok "q leaves the home screen with 0" || bad "home exit $rc"
	case "$o" in *"Model    Tiny-Q4_0"*) ok "home names the model" ;; *) bad "home did not name the model" ;; esac
	case "$o" in *"Runs on  the CPU: no NPU driver"*) ok "home says where it runs" ;; *) bad "no runs-on line" ;; esac
	case "$o" in *"Enter for Chat"*) ok "Enter means Chat when a model is here" ;; *) bad "default is not Chat" ;; esac
	o=$(printf '' | run "$SH" charsiu-config 2>&1); rc=$?
	[ "$rc" = 0 ] && ok "end of input leaves quietly" || bad "EOF exit $rc"

	# 4. Chat from home goes to the runner with the model, then back home
	o=$(printf '\nq\n' | run "$SH" charsiu-config 2>&1)
	case "$o" in *"RUNNER model=$T/home/.charsiu/models/Tiny-Q4_0.gguf"*) ok "Enter on home starts a chat with the model" ;;
	*) bad "Enter on home did not chat: $o" ;; esac
	# charsiu_run prints the key line (/new, /quit, Ctrl-C) itself; the frame
	# printing one too showed /quit twice
	case "$o" in *"/quit"*) bad "the chat frame repeats charsiu_run's /quit line" ;; *) ok "the chat frame leaves the key line to charsiu_run" ;; esac

	# 5. Settings > Conversation length > 1024, written to the file
	printf '3\n3\n2\nq\nq\n' | run "$SH" charsiu-config >/dev/null 2>&1
	o=$(run "$SH" charsiu-config get run.context </dev/null)
	[ "$o" = 1024 ] && ok "a setting chosen on screen is saved" || bad "context is $o, not 1024"
	printf '3\n2\n4\nq\nq\n' | run "$SH" charsiu-config >/dev/null 2>&1
	o=$(run "$SH" charsiu-config get npu.mode </dev/null)
	[ "$o" = cpu ] && ok "NPU off is saved as mode = cpu" || bad "npu.mode is $o"
	# choosing the NPU again also takes back an enable = no, which would win
	run "$SH" charsiu-config set npu.enable no >/dev/null </dev/null
	printf '3\n2\n2\nq\nq\n' | run "$SH" charsiu-config >/dev/null 2>&1
	o="$(run "$SH" charsiu-config get npu.mode </dev/null) $(run "$SH" charsiu-config get npu.enable </dev/null)"
	[ "$o" = "npu yes" ] && ok "NPU only is saved, and enable = no taken back" || bad "npu.mode and enable are $o"
	# Settings > Updates: a list of the three channels, one line each
	o=$(printf '3\n5\nq\nq\nq\n' | run "$SH" charsiu-config 2>&1)
	case "$o" in *"tagged releases only"*"the stable branch"*"the development branch"*) ok "Updates lists release, stable and dev in plain words" ;;
	*) bad "the channel list is not three plain lines" ;; esac
	printf '3\n5\n1\nq\nq\n' | run "$SH" charsiu-config >/dev/null 2>&1
	o=$(run "$SH" charsiu-config get update.channel </dev/null)
	[ "$o" = release ] && ok "the release channel chosen on screen is saved" || bad "update.channel is $o"
	printf '3\n5\n2\nq\nq\n' | run "$SH" charsiu-config >/dev/null 2>&1

	# 6. Models: a whisper file is described, not chosen
	: > "$T/home/.charsiu/models/ggml-whisper-tiny.gguf"
	o=$(printf '2\nggml-whisper-tiny\n\nq\nq\n' | run "$SH" charsiu-config 2>&1)
	case "$o" in *"turns speech into text"*) ok "a whisper model is explained" ;; *) bad "whisper not explained" ;; esac
	o=$(run "$SH" charsiu-config get model.path </dev/null)
	case "$o" in *Tiny-Q4_0.gguf) ok "and the chat model stays chosen" ;; *) bad "model became $o" ;; esac
	rm -f "$T/home/.charsiu/models/ggml-whisper-tiny.gguf"

	# 7. Doctor: the failure and its fix are on the first screen, the three
	#    missing tools are one line
	o=$(printf 'q\n' | run "$SH" charsiu-config --page doctor 2>&1)
	case "$o" in *"No NPU driver on this system"*"fix: "*"--kernel"*) ok "the doctor shows the fix" ;;
	*) bad "doctor summary: $o" ;; esac
	n=$(printf '%s\n' "$o" | grep -c 'is missing, so pictures')
	[ "$n" = 1 ] && ok "missing tools are one line" || bad "missing tools listed $n times"

	# 8. Setup: the shipped placeholder path, one model on disk -> chosen by
	#    itself, stamp written, "Menu" lands on home
	fresh
	o=$(printf '\nn\nq\n' | run "$SH" charsiu-config --setup 2>&1)
	case "$o" in *"[done]  Talking to: Tiny-Q4_0"*) ok "setup chose the only model" ;; *) bad "setup trail: $o" ;; esac
	[ -e "$T/home/.charsiu/.setup-done" ] && ok "setup marked itself done" || bad "no stamp"
	o=$(run "$SH" charsiu-config get model.path </dev/null)
	case "$o" in *Tiny-Q4_0.gguf) ok "and wrote it to the config" ;; *) bad "model.path is $o" ;; esac
	o=$(printf 'q\n' | run "$SH" charsiu-config --setup-once 2>&1)
	case "$o" in "") ok "--setup-once is silent once done" ;; *) bad "--setup-once spoke: $o" ;; esac
	o=$(run "$SH" charsiu-config get ui.start </dev/null)
	[ "$o" = menu ] && ok "plain setup leaves a bare charsiu on the menu" || bad "ui.start after plain setup is $o"
	# the start question, asked (it is skipped in plain mode unless told):
	# 2 = a chat straight away, written; Skip (q) keeps what was there
	fresh
	o=$(printf '\n2\nn\nq\n' | ASK_START=1 run "$SH" charsiu-config --setup 2>&1)
	case "$o" in *"When you type charsiu, open:"*"the menu (default)"*"a chat straight away"*) ok "setup asks what a bare charsiu opens" ;;
	*) bad "no start question: $o" ;; esac
	o=$(run "$SH" charsiu-config get ui.start </dev/null)
	[ "$o" = chat ] && ok "the setup's start answer is saved" || bad "ui.start is $o, not chat"
	fresh
	printf '\nq\nn\nq\n' | ASK_START=1 run "$SH" charsiu-config --setup >/dev/null 2>&1
	o=$(run "$SH" charsiu-config get ui.start </dev/null)
	[ "$o" = menu ] && ok "skipping the start question keeps the menu" || bad "ui.start after skip is $o"
	unset ASK_START   # a prefix assignment on a function can outlive the call in dash

	# 9. ui.start = chat keeps the old front door, and --help is not a dialog
	o=$(run "$SH" charsiu-config --help </dev/null 2>&1)
	case "$o" in *"charsiu-config set KEY VALUE"*) ok "--help prints usage" ;; *) bad "--help: $o" ;; esac
	IFS='|'
done
unset IFS

[ "$fail" = 0 ] && { echo "tui_plain: all passed"; exit 0; }
echo "tui_plain: $fail failed"
exit 1

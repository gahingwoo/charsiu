#!/bin/sh
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# charsiu serve against charsiu_run on a board: decode rate, start time and
# threads, interleaved, with what the shipped config gives them ([run] cpus =
# 4-7, threads = 4). An old charsiu_serve ignores -t, so its row shows what
# eight pool threads on four CPUs cost.
#
#   board_serve_threads.sh OLD_SERVE NEW_SERVE CHARSIU_RUN MODEL [REPS]
#
# `start` is from exec to "ready"; the first start of each model writes the
# weight cache (WORK/xdg) and is not a warm one. `packed` says what the start
# did with the packed cache: "reading" in the second rep of new and run is the
# file being shared. `text` is a hash of the reply: serve and run may differ,
# reps of one arm may not.
set -u
OLD=$1 NEW=$2 RUN=$3 MODEL=$4 REPS=${5:-3}
WORK=${WORK:-$PWD/serve-threads}; PORT=${PORT:-18434}
Q=${Q:-Explain in detail how a refrigerator works.}
mkdir -p "$WORK/xdg"; S=; trap '[ -z "$S" ] || kill $S 2>/dev/null' EXIT
E="CHARSIU_NPU=1 CHARSIU_NPU_QUANT=1 CHARSIU_NPU_W4V=1 CHARSIU_NPU_KMAX=1024
CHARSIU_NPU_W4_GROUP=1024 CHARSIU_NPU_MAXN=262144 CHARSIU_COEF_ELEMS=65536
CHARSIU_CPUS=4-7 CHARSIU_WCACHE=1 CHARSIU_DIAG=1 CHARSIU_SPEC=0 XDG_CACHE_HOME=$WORK/xdg"
now() { cut -d' ' -f1 /proc/uptime; }
since() { awk "BEGIN{printf \"%.1f\", $(now) - $1}"; }
packed() { grep -o 'packed cache.*' "$1" | sed 's/.*, //' | tail -1; }

serve() { # serve ARM BINARY
	L=$WORK/$1.log; t=$(now)
	env $E "$2" "$MODEL" --host 127.0.0.1 --port "$PORT" -c 2048 -t 4 > "$L" 2>&1 & S=$!
	until grep -q 'ready on' "$L"; do
		kill -0 $S 2>/dev/null || { echo "$1: did not start"; tail -3 "$L"; S=; return; }
		sleep 0.2
	done
	st=$(since "$t")
	r=$(curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -d \
		"{\"messages\":[{\"role\":\"user\",\"content\":\"$Q\"}],\"max_tokens\":256,\"temperature\":0}")
	th=$(awk '/^Threads/{print $2}' /proc/$S/status)
	kill $S; wait $S 2>/dev/null; S=
	printf '%-4s start %5s s  threads %2s  %s  packed %s  text %s\n' "$1" "$st" "$th" \
		"$(sed -n 's/.*reply \([0-9]*\) tok \([0-9.]*\) s.*/\1 \2/p' "$L" |
		   awk '{printf "%d tok in %s s = %.2f tok/s", $1, $2, $1/$2}')" "$(packed "$L")" \
		"$(printf %s "$r" | sed 's/.*"content":"//;s/"},"finish.*//' | md5sum | cut -c1-8)"
}
run() {
	L=$WORK/run.log; t=$(now)
	env $E "$RUN" "$MODEL" -c 2048 -t 4 --chat --sys "" -q --temp 0 --spec 0 -n 256 \
		-p "$Q" > "$WORK/run.out" 2> "$L"
	printf 'run  whole %5s s  %s  packed %s\n' "$(since "$t")" \
		"$(grep -ho 'gen [0-9]* tok in [0-9]* ms, [0-9.]* tok/s' "$WORK/run.out" "$L" | tail -1)" "$(packed "$L")"
}
i=0
while [ $i -lt "$REPS" ]; do
	i=$((i + 1)); echo "# rep $i, $(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null) mC"
	case $((i % 3)) in
	1) serve old "$OLD"; serve new "$NEW"; run ;;
	2) serve new "$NEW"; run; serve old "$OLD" ;;
	0) run; serve old "$OLD"; serve new "$NEW" ;;
	esac
done

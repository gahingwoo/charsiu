# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# charsiu-tui.sh: the dialog layer. Sourced, not run.
#
# whiptail when it is there, plain prompts when it is not. Both paths are real:
# the board image ships whiptail (newt, 1.8 MB), Debian and Armbian have it, and
# the plain path is what runs when someone pipes this into a script or runs it
# over a link too dumb for a full-screen redraw.
#
# EVERY FUNCTION HERE WRITES ITS PROMPT TO STDERR AND ITS ANSWER TO STDOUT,
# so `x=$(ui_input ...)` captures the answer and not the question. whiptail
# needs the 3>&1 1>&2 2>&3 dance for the same reason and gets it here once.
#
# A CANCELLED DIALOG IS NOT AN EMPTY ANSWER. ui_input and ui_menu return
# non-zero when the user backs out, so a caller can tell "they chose nothing"
# from "they left". Check the exit status, not the string.

CTUI=plain
command -v whiptail >/dev/null 2>&1 && CTUI=whiptail
[ -t 0 ] && [ -t 2 ] || CTUI=plain          # no terminal, no full screen
# whiptail REFUSES to run without TERM and prints "TERM environment variable
# needs set.", which a serial console often is. Measured: without this guard
# every dialog fails and, worse, the error text arrives where the answer should
# be (see the fd note below). Fall back rather than fail.
case "${TERM:-}" in ""|dumb|unknown) CTUI=plain ;; esac
[ -n "${CHARSIU_PLAIN:-}" ] && CTUI=plain

CTUI_TITLE="charsiu"

# CTUI_ASSUME makes every question answer itself, without a terminal. That is
# what a rehearsal piped into a container needs: a dry run writes nothing, so
# there is nothing to consent to, and refusing to run for want of a tty would
# be refusing to do the one thing that was asked.
#   CTUI_ASSUME=yes   take the affirmative
#   CTUI_ASSUME=no    take the negative
CTUI_ASSUME="${CTUI_ASSUME:-}"

if [ -t 2 ]; then
	T_B=$(printf '\033[1m'); T_G=$(printf '\033[1;32m'); T_R=$(printf '\033[1;31m')
	T_Y=$(printf '\033[1;33m'); T_D=$(printf '\033[2m'); T_0=$(printf '\033[0m')
else T_B=; T_G=; T_R=; T_Y=; T_D=; T_0=; fi

# ui_msg TEXT           say something and wait for acknowledgement
# A THREE LINE MESSAGE IN A TWENTY ROW BOX LOOKS BROKEN, and every dialog
# here was a fixed 20x74 whatever it held. whiptail will not size itself, so
# measure the text: the widest line for the width, the wrapped line count for
# the height, both clamped to the terminal.
#
# AND `stty size` REPORTS 0 0 ON A SERIAL CONSOLE, which has no way to tell
# anyone how big it is. Falling through with zero would ask for a box of no
# rows; 24x80 is what a serial terminal is until told otherwise.
ctui_size() {   # ctui_size TEXT EXTRA_ROWS  ->  sets BOX_H, BOX_W
	_sz=$(stty size 2>/dev/null || echo "0 0")
	_r=${_sz%% *}; _c=${_sz##* }
	case "$_r" in ''|*[!0-9]*) _r=0 ;; esac
	case "$_c" in ''|*[!0-9]*) _c=0 ;; esac
	[ "$_r" -ge 10 ] || _r=24
	[ "$_c" -ge 40 ] || _c=80

	_inner=$((_c - 8))
	[ "$_inner" -gt 72 ] && _inner=72

	BOX_W=$(printf '%s\n' "$1" | awk -v m="$_inner" '
		{ w = length($0); if (w > m) w = m; if (w > b) b = w }
		END { print b + 6 }')
	BOX_H=$(printf '%s\n' "$1" | awk -v m="$_inner" -v x="${2:-2}" '
		{ n = length($0); t += (n == 0 ? 1 : int((n + m - 1) / m)) }
		END { print t + 4 + x }')
	[ "$BOX_W" -ge 40 ] || BOX_W=40
	[ "$BOX_W" -le $((_c - 4)) ] || BOX_W=$((_c - 4))
	[ "$BOX_H" -ge 7 ] || BOX_H=7
	[ "$BOX_H" -le $((_r - 2)) ] || BOX_H=$((_r - 2))
}

ui_msg() {
	if [ -n "$CTUI_ASSUME" ]; then printf '\n%s\n' "$1" >&2; return 0; fi
	if [ "$CTUI" = whiptail ]; then
		ctui_size "$1" 2
		whiptail --title "$CTUI_TITLE" --msgbox "$1" "$BOX_H" "$BOX_W"
	else
		printf '\n%s\n\n%spress enter%s ' "$1" "$T_D" "$T_0" >&2
		read -r _ || true
	fi
}

# ui_note TEXT          say something and keep going
ui_note() {
	if [ "$CTUI" = whiptail ]; then
		ctui_size "$1" 0
		whiptail --title "$CTUI_TITLE" --infobox "$1" "$BOX_H" "$BOX_W"
		sleep 1
	else
		printf '\n%s\n' "$1" >&2
	fi
}

# ui_yesno TEXT [defaultno]  returns 0 for yes
ui_yesno() {
	if [ -n "$CTUI_ASSUME" ]; then
		printf '\n%s\n  [assuming %s]\n' "$1" "$CTUI_ASSUME" >&2
		[ "$CTUI_ASSUME" = yes ] && return 0 || return 1
	fi
	if [ "$CTUI" = whiptail ]; then
		ctui_size "$1" 2
		if [ "${2:-}" = defaultno ]; then
			whiptail --title "$CTUI_TITLE" --defaultno --yesno "$1" "$BOX_H" "$BOX_W"
		else
			whiptail --title "$CTUI_TITLE" --yesno "$1" "$BOX_H" "$BOX_W"
		fi
	else
		if [ "${2:-}" = defaultno ]; then d="y/N"; else d="Y/n"; fi
		printf '\n%s\n\n  [%s] ' "$1" "$d" >&2
		read -r a || a=""
		case "$a" in
		y|Y|yes|YES) return 0 ;;
		n|N|no|NO)   return 1 ;;
		"")          [ "${2:-}" = defaultno ] && return 1 || return 0 ;;
		*)           return 1 ;;
		esac
	fi
}

# ui_input PROMPT DEFAULT   the answer on stdout; non-zero if cancelled
#
# THE fd DANCE PUTS whiptail's ERRORS WHERE THE ANSWER GOES. 3>&1 1>&2 2>&3
# swaps stdout and stderr so the selection comes back on stdout, and so does
# any diagnostic whiptail decides to print. Measured: with TERM unset the caller
# received the string "TERM environment variable needs set." as the user's
# answer. Capture first, echo only if whiptail actually succeeded.
ui_input() {
	if [ -n "$CTUI_ASSUME" ]; then echo "$2"; return 0; fi
	if [ "$CTUI" = whiptail ]; then
		ctui_size "$1" 4
		_o=$(whiptail --title "$CTUI_TITLE" --inputbox "$1" "$BOX_H" "$BOX_W" "$2" 3>&1 1>&2 2>&3) \
			|| return 1
		echo "$_o"
	else
		printf '\n%s\n  [%s]: ' "$1" "$2" >&2
		read -r a || return 1
		[ -n "$a" ] && echo "$a" || echo "$2"
	fi
}

# ctui_fit WIDTH tag desc ...: sets FIT_ROOM, the room a description has
# beside the widest tag; ctui_cut cuts one to it.
# A row wider than the box is drawn over its right border by newt -- the
# model wizard's notes did that at 80 columns -- so cut it here, with "..",
# rather than leave the box looking broken.
ctui_fit() {
	_fw=$1; shift
	_ft=0
	_fk=1
	for _fx in "$@"; do
		if [ "$_fk" = 1 ]; then [ ${#_fx} -gt "$_ft" ] && _ft=${#_fx}; _fk=0; else _fk=1; fi
	done
	FIT_ROOM=$((_fw - _ft - 12))
	[ "$FIT_ROOM" -ge 10 ] || FIT_ROOM=10
}
ctui_cut() {   # ctui_cut TEXT -> TEXT cut to $FIT_ROOM
	if [ ${#1} -le "$FIT_ROOM" ]; then printf '%s' "$1"
	else printf '%s..' "$(printf '%s' "$1" | cut -c1-$((FIT_ROOM - 2)))"; fi
}

# ui_menu TEXT  tag1 desc1  tag2 desc2 ...   the chosen tag on stdout
ui_menu() {
	text="$1"; shift
	# assuming an ANSWER to a menu is not possible, so it declines instead
	# of guessing which entry someone meant.
	if [ -n "$CTUI_ASSUME" ]; then printf '\n%s\n  [skipped]\n' "$text" >&2; return 1; fi
	if [ "$CTUI" = whiptail ]; then
		# THE BOX WAS n + 9 ROWS WHATEVER THE TEXT WAS, so a five-line
		# question over a twelve-row list lost its last four lines: the
		# model wizard's explanation of q4 against q8 was never seen.
		# Size it from the text, fit it to the terminal, and let the list
		# scroll when both do not fit.
		ui_dims
		n=$(( $# / 2 ))
		_mw=$((COLS - 4)); [ "$_mw" -gt 76 ] && _mw=76
		_ml=$(printf '%s\n' "$text" | awk -v m=$((_mw - 4)) '
			{ k = length($0); t += (k == 0 ? 1 : int((k + m - 1) / m)) } END { print t }')
		_mh=$((_ml + n + 7))
		[ "$_mh" -le $((ROWS - 3)) ] || _mh=$((ROWS - 3))
		_mlh=$((_mh - _ml - 7))
		[ "$_mlh" -ge 3 ] || _mlh=3
		[ "$_mlh" -le "$n" ] || _mlh=$n
		ctui_fit "$_mw" "$@"
		_mi=0
		while [ "$_mi" -lt "$n" ]; do
			_mt=$1; _md=$2; shift 2
			set -- "$@" "$_mt" "$(ctui_cut "$_md")"
			_mi=$((_mi + 1))
		done
		# same trap as ui_input: capture, then decide. And the button says
		# what it does: <Ok> on a list of downloads reads as "fine", not as
		# "fetch this one".
		_o=$(whiptail --title "$CTUI_TITLE" --ok-button Select --menu "$text" \
			"$_mh" "$_mw" "$_mlh" "$@" 3>&1 1>&2 2>&3) || return 1
		echo "$_o"
	else
		printf '\n%s\n\n' "$text" >&2
		i=0
		# "$@" is consumed as we walk it, so the tags are stashed in
		# positional slots that survive the loop.
		set -- "$@"
		saved=""
		while [ $# -ge 2 ]; do
			i=$((i + 1))
			printf '  %2d) %-22s %s\n' "$i" "$1" "$2" >&2
			saved="$saved $1"
			shift 2
		done
		printf '\n  > ' >&2
		read -r c || return 1
		case "$c" in
		''|*[!0-9]*) return 1 ;;
		esac
		[ "$c" -ge 1 ] && [ "$c" -le "$i" ] || return 1
		# shellcheck disable=SC2086
		set -- $saved
		eval "echo \${$c}"
	fi
}

# ui_progress TEXT  run the rest of a pipeline under a gauge. Reads
# percentages on stdin, one integer per line.
ui_progress() {
	if [ "$CTUI" = whiptail ]; then
		ctui_size "$1" 3
		whiptail --title "$CTUI_TITLE" --gauge "$1" "$BOX_H" "$BOX_W" 0
	else
		printf '\n%s\n' "$1" >&2
		while read -r pct; do printf '\r  %3s%%' "$pct" >&2; done
		printf '\n' >&2
	fi
}

# ui_pane FILE: a scrollable pane for output that is a report rather than a
# question. Plain mode does nothing, because there the text already went to the
# screen in the order it was produced.
ui_pane() {
	# THIS WAS THE ONE DIALOG --yes DID NOT COVER. Every question honoured
	# CTUI_ASSUME and this report did not, so `charsiu update --auto` ran
	# unattended right up to the doctor's pane and then waited for an Enter
	# nobody was there to press. The text already went to stderr through
	# tee; a pane is only ever a second showing of it.
	if [ -n "$CTUI_ASSUME" ]; then return 0; fi
	if [ "$CTUI" = whiptail ] && [ -s "$1" ]; then
		# NOT --scrolltext. It moves focus off the button, so Enter stops
		# dismissing the dialog and the install hangs on its last screen with
		# no way out that a serial console makes obvious. A plain --textbox
		# already scrolls with the arrow keys AND still exits on Enter;
		# --scrolltext only forces the scrollbar to be drawn.
		whiptail --title "$CTUI_TITLE" --textbox "$1" 22 76
	fi
}

# ui_ok / ui_bad / ui_warn: one line of report, for the plain path and for
# anything a dialog would be too heavy for.
ui_ok()   { printf '  %s[ OK ]%s %s\n' "$T_G" "$T_0" "$*" >&2; }
ui_bad()  { printf '  %s[FAIL]%s %s\n' "$T_R" "$T_0" "$*" >&2; }
ui_warn() { printf '  %s[WARN]%s %s\n' "$T_Y" "$T_0" "$*" >&2; }
ui_info() { printf '  %s[INFO]%s %s\n' "$T_D" "$T_0" "$*" >&2; }
ui_hdr()  { printf '\n%s%s%s\n' "$T_B" "$*" "$T_0" >&2; }

# ---------------------------------------------------------------------------
# THE SCREEN LAYER: what charsiu-config's home, setup and pages are drawn
# with. Additive on purpose -- ui_menu and friends above keep their contracts,
# because charsiu-get and the installer call them.
#
# What these do differently, each for a reason measured on the old screens:
#
#   * buttons say what they do. whiptail's <Ok>/<Cancel> on a menu of models
#     meant Tab-then-Enter started a 92 MB download: Tab lands on <Ok>, not on
#     the way out. raspi-config and armbian-config label them Select / Back /
#     Exit, and so does this.
#   * the menu remembers where you were (--default-item), as ollama's launcher
#     does with its last selection: coming back from a page lands on it.
#   * a report is SHOWN, in a pane that waits, and never printed behind a
#     dialog. The old status page ran the doctor, printed to a terminal that
#     whiptail redrew a moment later, and returned: the report flashed and
#     was gone.
#   * plain mode takes a number, the tag, or Enter for the highlighted entry,
#     and q to go back, and says so on the prompt line.
# ---------------------------------------------------------------------------

# ui_dims: ROWS and COLS of the terminal, 24x80 when it cannot say (a serial
# console reports 0 0; see ctui_size).
ui_dims() {
	_sz=$(stty size 2>/dev/null || echo "0 0")
	ROWS=${_sz%% *}; COLS=${_sz##* }
	case "$ROWS" in ''|*[!0-9]*) ROWS=0 ;; esac
	case "$COLS" in ''|*[!0-9]*) COLS=0 ;; esac
	[ "$ROWS" -ge 12 ] || ROWS=24
	[ "$COLS" -ge 40 ] || COLS=80
}

# ui_pick [-t TITLE] [-d DEFAULT] [-o OK] [-b BACK] TEXT  tag desc  tag desc ...
#   the chosen tag on stdout; non-zero when the person backs out.
ui_pick() {
	_pt=$CTUI_TITLE; _pd=""; _po="Select"; _pb="Back"
	while :; do
		case "${1:-}" in
		-t) _pt=$2; shift 2 ;;
		-d) _pd=$2; shift 2 ;;
		-o) _po=$2; shift 2 ;;
		-b) _pb=$2; shift 2 ;;
		*)  break ;;
		esac
	done
	_ptext=$1; shift
	if [ -n "$CTUI_ASSUME" ]; then printf '\n%s\n  [skipped]\n' "$_ptext" >&2; return 1; fi
	if [ "$CTUI" = whiptail ]; then
		ui_dims
		_pn=$(( $# / 2 ))
		_pw=$((COLS - 4)); [ "$_pw" -gt 76 ] && _pw=76
		_pl=$(printf '%s\n' "$_ptext" | awk -v m=$((_pw - 4)) '
			{ n = length($0); t += (n == 0 ? 1 : int((n + m - 1) / m)) } END { print t }')
		_ph=$((_pl + _pn + 7))
		[ "$_ph" -le $((ROWS - 3)) ] || _ph=$((ROWS - 3))
		_plh=$((_ph - _pl - 7))
		[ "$_plh" -ge 3 ] || _plh=3
		[ "$_plh" -le "$_pn" ] || _plh=$_pn
		ctui_fit "$_pw" "$@"
		_pi=0
		while [ "$_pi" -lt "$_pn" ]; do
			_ptg=$1; _pds=$2; shift 2
			set -- "$@" "$_ptg" "$(ctui_cut "$_pds")"
			_pi=$((_pi + 1))
		done
		set -- --title "$_pt" --ok-button "$_po" --cancel-button "$_pb" \
			${CTUI_BACKTITLE:+--backtitle "$CTUI_BACKTITLE"} \
			${_pd:+--default-item "$_pd"} \
			--menu "$_ptext" "$_ph" "$_pw" "$_plh" "$@"
		_o=$(whiptail "$@" 3>&1 1>&2 2>&3) || return 1
		echo "$_o"
		return 0
	fi
	# plain: a numbered list. "$@" is walked twice, so it is not consumed.
	[ "$_pt" != "$CTUI_TITLE" ] && printf '\n%s%s%s' "$T_B" "$_pt" "$T_0" >&2
	printf '\n%s\n\n' "$_ptext" >&2
	_pi=0; _pdn=""
	_pk=1
	for _px in "$@"; do
		if [ "$_pk" = 1 ]; then _ptag=$_px; _pk=0; continue; fi
		_pk=1; _pi=$((_pi + 1))
		_pm="  "; [ "$_ptag" = "$_pd" ] && { _pm="> "; _pdn=$_pi; }
		printf '%s%2d) %-12s %s\n' "$_pm" "$_pi" "$_ptag" "$_px" >&2
	done
	_ph="1-$_pi"; [ -n "$_pd" ] && _ph="$_ph, Enter for $_pd"
	printf '\n  choose %s, q for %s: ' "$_ph" "$(echo "$_pb" | tr 'A-Z' 'a-z')" >&2
	read -r _pc || return 1
	case "$_pc" in
	q|Q|b|B) return 1 ;;
	"") [ -n "$_pd" ] && { echo "$_pd"; return 0; }; return 1 ;;
	esac
	_pi=0; _pk=1
	for _px in "$@"; do
		if [ "$_pk" = 1 ]; then
			_pk=0; _pi=$((_pi + 1))
			if [ "$_pc" = "$_pi" ] || [ "$_pc" = "$_px" ]; then echo "$_px"; return 0; fi
			continue
		fi
		_pk=1
	done
	printf '  "%s" is not one of them.\n' "$_pc" >&2
	return 1
}

# ui_ask [-t TITLE] TEXT YES_LABEL NO_LABEL [defaultno]   0 for the first
ui_ask() {
	_at=$CTUI_TITLE
	[ "${1:-}" = -t ] && { _at=$2; shift 2; }
	if [ -n "$CTUI_ASSUME" ]; then
		printf '\n%s\n  [assuming %s]\n' "$1" "$CTUI_ASSUME" >&2
		[ "$CTUI_ASSUME" = yes ]; return
	fi
	if [ "$CTUI" = whiptail ]; then
		ctui_size "$1" 2
		if [ "${4:-}" = defaultno ]; then
			whiptail --title "$_at" ${CTUI_BACKTITLE:+--backtitle "$CTUI_BACKTITLE"} \
				--yes-button "$2" --no-button "$3" --defaultno --yesno "$1" "$BOX_H" "$BOX_W"
		else
			whiptail --title "$_at" ${CTUI_BACKTITLE:+--backtitle "$CTUI_BACKTITLE"} \
				--yes-button "$2" --no-button "$3" --yesno "$1" "$BOX_H" "$BOX_W"
		fi
		return
	fi
	[ "$_at" != "$CTUI_TITLE" ] && printf '\n%s%s%s' "$T_B" "$_at" "$T_0" >&2
	if [ "${4:-}" = defaultno ]; then _ad="y = $2, Enter = $3"; else _ad="Enter = $2, n = $3"; fi
	printf '\n%s\n\n  [%s] ' "$1" "$_ad" >&2
	read -r _aa || _aa=n
	case "$_aa" in
	y|Y|yes|YES) return 0 ;;
	"") [ "${4:-}" = defaultno ] && return 1 || return 0 ;;
	*) return 1 ;;
	esac
}

# ui_say [-t TITLE] TEXT [BUTTON]   a message that waits for its button
ui_say() {
	_st=$CTUI_TITLE
	[ "${1:-}" = -t ] && { _st=$2; shift 2; }
	if [ -n "$CTUI_ASSUME" ]; then printf '\n%s\n' "$1" >&2; return 0; fi
	if [ "$CTUI" = whiptail ]; then
		ctui_size "$1" 2
		whiptail --title "$_st" ${CTUI_BACKTITLE:+--backtitle "$CTUI_BACKTITLE"} \
			--ok-button "${2:-OK}" --msgbox "$1" "$BOX_H" "$BOX_W"
		return 0
	fi
	[ "$_st" != "$CTUI_TITLE" ] && printf '\n%s%s%s' "$T_B" "$_st" "$T_0" >&2
	printf '\n%s\n\n%s[Enter]%s ' "$1" "$T_D" "$T_0" >&2
	read -r _ || true
}

# ui_view TITLE FILE   a report, in a pane that scrolls and waits
ui_view() {
	[ -n "$CTUI_ASSUME" ] && { cat "$2" >&2; return 0; }
	if [ "$CTUI" = whiptail ]; then
		ui_dims
		_vw=$((COLS - 4)); [ "$_vw" -gt 100 ] && _vw=100
		whiptail --title "$1" ${CTUI_BACKTITLE:+--backtitle "$CTUI_BACKTITLE"} \
			--ok-button Back --textbox "$2" $((ROWS - 2)) "$_vw"
		return 0
	fi
	printf '\n%s%s%s\n\n' "$T_B" "$1" "$T_0" >&2
	cat "$2" >&2
	printf '\n%s[Enter]%s ' "$T_D" "$T_0" >&2
	read -r _ || true
}

# ui_number TEXT DEFAULT MIN MAX   a whole number in range, or non-zero
ui_number() {
	_nv=$2
	while :; do
		_nv=$(ui_input "$1" "$_nv") || return 1
		case "$_nv" in
		''|*[!0-9]*) ;;
		*) if [ "$_nv" -ge "$3" ] && [ "$_nv" -le "$4" ]; then echo "$_nv"; return 0; fi ;;
		esac
		ui_say "\"$_nv\" is not a number from $3 to $4." "Try again"
		_nv=$2
	done
}

# ui_clear: a fresh screen before something that is not a dialog (a chat, a
# download). Only on a terminal, and never under CHARSIU_PLAIN, where the
# scrollback is the record.
ui_clear() {
	[ "$CTUI" = whiptail ] && [ -t 2 ] && printf '\033[H\033[2J' >&2
	return 0
}

/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * lineedit - the input line of a conversation, on a terminal.
 *
 * A small editor with a completion menu under the line: termios and ANSI
 * escapes, no library. It is only ever used when stdin and stdout are both a
 * terminal and TERM says the terminal can take escapes; everything else
 * (a pipe, a script, TERM=dumb, CHARSIU_PLAIN=1) keeps reading with fgets,
 * which is what the board harness feeds.
 */
#ifndef CHARSIU_LINEEDIT_H
#define CHARSIU_LINEEDIT_H

#include <stddef.h>

/* one row of the menu */
struct le_item {
	char text[320];    /* what the line becomes when this row is taken */
	char label[96];    /* the left column, e.g. "/model [NAME]" */
	char desc[160];    /* the right column, one line */
	/*
	 * 0: takes nothing, 1: takes an optional argument, 2: needs one.
	 * Tab completes to text plus a space when it takes one. Enter on a
	 * line that already reads text runs it, unless it needs an argument;
	 * Enter on a partial line completes it as Tab does.
	 */
	int args;
};

/*
 * The rows for the line as it stands, at most `max`. Return how many; zero
 * closes the menu. Called on every change to the line.
 */
typedef int (*le_complete_fn)(const char *line, struct le_item *out, int max,
			      void *ctx);

#define LE_EOF        (-1)   /* Ctrl-D on an empty line, or stdin closed */
#define LE_INTERRUPT  (-2)   /* Ctrl-C on an empty line */

/*
 * 1 when the editor will be used: stdin and stdout are a terminal, TERM is
 * set and not "dumb", and CHARSIU_PLAIN is not set to something true.
 */
int le_usable(void);

/*
 * Read one line into out (NUL terminated, no trailing newline). The line may
 * hold newlines when several lines were pasted. Returns its length, LE_EOF or
 * LE_INTERRUPT. The terminal is in raw mode only inside this call.
 */
int le_readline(const char *prompt, char *out, size_t outsz,
		le_complete_fn complete, void *ctx);

void le_history_add(const char *line);

/* put the terminal back the way it was found; safe to call any time */
void le_restore(void);

/* display columns of a UTF-8 string, CJK counting two (for tests) */
int le_width(const char *s, size_t n);

#endif

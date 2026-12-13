// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * lineedit_drive - the conversation's input line with no model behind it.
 *
 * tests/slash_menu.py runs this on a pseudo-terminal and types at it: the
 * menu, completion, editing, CJK, paste, history, Ctrl-C and the terminal
 * being put back. Every line read is printed as "GOT [...]" so the test can
 * see exactly what the editor returned, and the commands that need no model
 * (/help, /models, /model NAME, /set, /bye) run through the real chat_command,
 * so /model NAME really does start this program again with the other file.
 *
 *   lineedit_drive MODEL.gguf
 */

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../tools/chatcmd.h"

int main(int argc, char **argv)
{
	static char line[32768];
	struct chat c;
	float temp = 0.0f, top_p = 0.9f;
	const char *sys = "You are a helpful assistant.";
	int conv = 0;

	if (argc < 2) {
		fprintf(stderr, "usage: lineedit_drive MODEL.gguf\n");
		return 2;
	}
	memset(&c, 0, sizeof(c));
	c.conv = &conv;
	c.sys = &sys;
	c.temp = &temp;
	c.top_p = &top_p;
	c.path = argv[1];
	c.argc = argc;
	c.argv = argv;
	chat_setup(&c, NULL);
	printf("MODEL %s editor=%d\n", strrchr(argv[1], '/') ?
	       strrchr(argv[1], '/') + 1 : argv[1], le_usable());
	fflush(stdout);

	for (;;) {
		int r;

		if (le_usable()) {
			fputs("\n", stdout);
			r = le_readline("> ", line, sizeof(line), chat_complete,
					&c);
		} else {
			fputs("\n> ", stdout);
			fflush(stdout);
			r = fgets(line, 4096, stdin) ? 0 : LE_EOF;
			line[strcspn(line, "\n")] = 0;
		}
		if (r == LE_EOF) {
			printf("EOF\n");
			break;
		}
		if (r == LE_INTERRUPT) {
			printf("INTERRUPT\n");
			break;
		}
		le_history_add(line);
		printf("GOT [%s]\n", line);
		if (line[0] == '/' && strncmp(line, "/stats", 6) &&
		    strncmp(line, "/clear", 6) && strncmp(line, "/new", 4) &&
		    strncmp(line, "/retry", 6) && strncmp(line, "/load", 5) &&
		    strncmp(line, "/image", 6)) {
			r = chat_command(&c, line, sizeof(line));
			printf("CMD %d\n", r);
			if (r == CHAT_QUIT)
				break;
		}
		fflush(stdout);
	}
	return 0;
}

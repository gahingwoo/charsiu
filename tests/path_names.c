// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2027 Jiaxing Hu <gahing@gahingwoo.com> */
/* src/pathname.h as Linux has it and, with CHARSIU_BACKSLASH_PATHS, as Windows */
#include <stdio.h>
#include "../src/pathname.h"

int main(void)
{
	static const struct { const char *p, *lin, *win; } t[] = {
		{ "a.gguf",              "a.gguf",              "a.gguf" },
		{ "/opt/m/a.gguf",       "a.gguf",              "a.gguf" },
		{ "C:\\npu\\a.gguf",     "C:\\npu\\a.gguf",     "a.gguf" },
		{ "C:\\npu/m/a.gguf",    "a.gguf",              "a.gguf" },
		{ "C:/npu\\m\\a.gguf",   "npu\\m\\a.gguf",      "a.gguf" },
		{ "m/",                  "",                    "" },
	};
	int bad = 0;

	for (unsigned i = 0; i < sizeof(t) / sizeof(t[0]); i++) {
#ifdef CHARSIU_BACKSLASH_PATHS
		const char *want = t[i].win;
#else
		const char *want = t[i].lin;
#endif
		if (strcmp(path_name(t[i].p), want)) {
			printf("path_names: %s gave %s, not %s\n", t[i].p,
			       path_name(t[i].p), want);
			bad++;
		}
	}
	printf("path_names: %s\n", bad ? "FAIL" : "PASS");
	return bad != 0;
}

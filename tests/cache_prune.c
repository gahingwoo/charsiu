// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * THE WEIGHT CACHE DIRECTORY'S CEILING, driven on files that are not models.
 *
 * Four "models" of 3 MB each (a .wq of 2 MB and a .wq.pk of 1 MB), ages a
 * day apart, plus a stray file that is not a cache. charsiu_cache_prune with
 * a 7 MB ceiling must remove the two oldest models whole (both files of
 * each), keep the one named `keep` even though it is the OLDEST, leave the
 * stray file alone, and report what is left. A cap above the total removes
 * nothing.
 */

#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "charsiu.h"
#include "charsiu_llm.h"

static char dir[256];

static void mk(const char *name, size_t bytes, int age_days)
{
	char p[512];
	struct timespec ts[2];
	FILE *f;

	snprintf(p, sizeof(p), "%s/%s", dir, name);
	f = fopen(p, "wb");
	if (!f) {
		perror(p);
		exit(2);
	}
	if (bytes) {
		fseek(f, (long)bytes - 1, SEEK_SET);
		fputc(0, f);
	}
	fclose(f);
	ts[0].tv_sec = ts[1].tv_sec = time(NULL) - age_days * 86400;
	ts[0].tv_nsec = ts[1].tv_nsec = 0;
	utimensat(AT_FDCWD, p, ts, 0);
}

static int there(const char *name)
{
	char p[512];
	struct stat sb;

	snprintf(p, sizeof(p), "%s/%s", dir, name);
	return !stat(p, &sb);
}

int main(void)
{
	static const char *const m[] = { "a.gguf", "b.gguf", "c.gguf", "d.gguf" };
	char keep[512], n[128];
	long long left;
	int bad = 0;

	snprintf(dir, sizeof(dir), "/tmp/charsiu-cache-prune.%d", (int)getpid());
	if (mkdir(dir, 0755)) {
		perror(dir);
		return 2;
	}
	/* a is the oldest and is the one in use */
	for (int i = 0; i < 4; i++) {
		snprintf(n, sizeof(n), "%s.wq", m[i]);
		mk(n, 2u << 20, 10 - i);
		snprintf(n, sizeof(n), "%s.wq.pk", m[i]);
		mk(n, 1u << 20, 10 - i);
	}
	mk("notes.txt", 5u << 20, 20);
	snprintf(keep, sizeof(keep), "%s/a.gguf.wq", dir);

	left = charsiu_cache_prune(keep, 64ull << 20);
	if (left != 12ll << 20) {
		fprintf(stderr, "cache_prune: under the cap it left %lld\n", left);
		bad = 1;
	}
	left = charsiu_cache_prune(keep, 7ull << 20);
	if (left != 6ll << 20 ||
	    !there("a.gguf.wq") || !there("a.gguf.wq.pk") ||
	    there("b.gguf.wq") || there("b.gguf.wq.pk") ||
	    there("c.gguf.wq") || there("c.gguf.wq.pk") ||
	    !there("d.gguf.wq") || !there("d.gguf.wq.pk") ||
	    !there("notes.txt")) {
		fprintf(stderr, "cache_prune: wrong files removed (left %lld)\n",
			left);
		bad = 1;
	}
	if (!charsiu_cache_room(keep, 1, 0) ||
	    charsiu_cache_room(keep, 1ull << 62, 0)) {
		fprintf(stderr, "cache_prune: the free-space check is wrong\n");
		bad = 1;
	}
	{
		char cmd[300];

		snprintf(cmd, sizeof(cmd), "rm -rf %s", dir);
		if (system(cmd))
			bad = 1;
	}
	if (!bad)
		printf("cache_prune: least recently used models removed whole, "
		       "the one in use and other files kept\n");
	return bad;
}

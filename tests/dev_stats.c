// SPDX-License-Identifier: GPL-2.0-or-later
/*
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 *
 * THE DEVICE LAYER'S OWN COUNTERS (src/device.c, CHARSIU_DEV_STATS). The desk
 * has no NPU, so the device here is /dev/null: it opens, and every ioctl on
 * it fails with ENOTTY. That is enough to hold the line to what was called,
 * because a call that fails is still a call:
 *
 *   one submit of one job of two tasks, one wait, one poll, one FINI_BO, on
 *   an 8192 byte buffer, must be reported as exactly that, with the bytes
 *   the kernel was asked to sync; no buffer was made, so allocs is 0;
 *
 *   and with the switch unset the same calls must print no such line.
 *
 * The line is read by scripts on both systems (the Windows device layer
 * prints the same keys), so a key that is renamed fails here first.
 */
#define _DEFAULT_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "charsiu.h"

/* the calls, with stderr in `file`; 0 if the device opened */
static int calls(const char *file)
{
	struct charsiu_task t[2] = { { 0x1000, 8 }, { 0x2000, 8 } };
	struct charsiu_joblist job = { t, 2, NULL, 0, NULL, 0 };
	struct charsiu_bo bo = { 1, 0x3000, 8192, NULL };
	struct charsiu_device *dev;

	if (!freopen(file, "w", stderr))
		return 2;
	dev = charsiu_open(NULL);
	if (!dev)
		return 1;
	(void)charsiu_submit_jobs(dev, &job, 1);
	(void)charsiu_bo_prep(dev, &bo, 1000000);
	(void)charsiu_bo_poll(dev, &bo);
	(void)charsiu_bo_fini(dev, &bo);
	charsiu_close(dev);
	fflush(stderr);
	return 0;
}

/* the devstat line of `file` into buf; 0 if there is none */
static int line_of(const char *file, char *buf, size_t n)
{
	FILE *f = fopen(file, "r");
	int found = 0;

	while (f && fgets(buf, (int)n, f))
		if (!strncmp(buf, "charsiu devstat ", 16)) {
			found = 1;
			break;
		}
	if (f)
		fclose(f);
	return found;
}

/* " key=value" in the line, value as a number; -1 if the key is not there */
static long long key(const char *line, const char *name)
{
	char pat[64];
	const char *p;

	snprintf(pat, sizeof(pat), " %s=", name);
	p = strstr(line, pat);
	return p ? atoll(p + strlen(pat)) : -1;
}

static int run(const char *file, int stats)
{
	pid_t kid = fork();
	int st;

	if (kid == 0) {
		setenv("CHARSIU_SOC", "rk3576", 1);
		setenv("CHARSIU_ACCEL", "/dev/null", 1);
		setenv("CHARSIU_NPU_LOCK", "0", 1);
		setenv("CHARSIU_NPU_SPIN_US", "0", 1);
		setenv("CHARSIU_NO_CRASH_NOTE", "1", 1);
		if (stats)
			setenv("CHARSIU_DEV_STATS", "1", 1);
		else
			unsetenv("CHARSIU_DEV_STATS");
		_exit(calls(file));
	}
	if (kid < 0 || waitpid(kid, &st, 0) != kid)
		return -1;
	return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

int main(void)
{
	static const struct { const char *name; long long want; } want[] = {
		{ "dev", 0 }, { "submits", 1 }, { "jobs", 1 }, { "tasks", 2 },
		{ "waits", 1 }, { "prep_calls", 2 }, { "prep_bytes", 16384 },
		{ "polls", 1 }, { "poll_busy", 0 }, { "finis", 1 },
		{ "fini_bytes", 8192 }, { "allocs", 0 }, { "alloc_bytes", 0 },
	};
	static const char *const timed[] = { "submit_us", "wait_us", "poll_us",
					     "fini_us", "alloc_us" };
	char file[] = "/tmp/charsiu-dev-stats-test-XXXXXX";
	char line[1024];
	int fd = mkstemp(file), r, bad = 0;

	if (fd < 0)
		return perror("setup"), 2;
	close(fd);

	r = run(file, 1);
	if (r)
		return fprintf(stderr, "dev_stats: the calls did not run (%d)\n", r), 1;
	if (!line_of(file, line, sizeof(line)))
		return fprintf(stderr, "dev_stats: CHARSIU_DEV_STATS=1 printed "
			       "no devstat line\n"), 1;
	if (!strstr(line, " os=linux ") || !strstr(line, " driver=rocket "))
		bad++, fprintf(stderr, "dev_stats: the line does not say which "
			       "system and driver it is from\n");
	for (unsigned i = 0; i < sizeof(want) / sizeof(want[0]); i++)
		if (key(line, want[i].name) != want[i].want)
			bad++, fprintf(stderr, "dev_stats: %s is %lld, expected %lld\n",
				       want[i].name, key(line, want[i].name), want[i].want);
	for (unsigned i = 0; i < sizeof(timed) / sizeof(timed[0]); i++)
		if (key(line, timed[i]) < 0)
			bad++, fprintf(stderr, "dev_stats: no %s\n", timed[i]);
	if (bad)
		return fprintf(stderr, "dev_stats: the line was: %s", line), 1;

	r = run(file, 0);
	if (r)
		return fprintf(stderr, "dev_stats: the calls did not run without "
			       "the switch (%d)\n", r), 1;
	if (line_of(file, line, sizeof(line)))
		return fprintf(stderr, "dev_stats: a devstat line without "
			       "CHARSIU_DEV_STATS\n"), 1;
	unlink(file);
	printf("dev_stats: ok\n");
	return 0;
}

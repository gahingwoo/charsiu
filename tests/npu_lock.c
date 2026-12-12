// SPDX-License-Identifier: GPL-2.0-or-later
/*
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 *
 * ONE PROCESS ON THE NPU AT A TIME (src/device.c charsiu_npu_lock). A child
 * takes the lock and holds it for 0.6 s; the parent's lock must wait for it,
 * must find the child's pid in the file while it waits, and must hold the
 * lock afterwards with its own pid written. A second call in the same
 * process must not wait on itself (one process opens the device per core).
 * CHARSIU_NPU_LOCK=0 must not lock at all.
 */
#define _DEFAULT_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "charsiu.h"

static double now(void)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec + t.tv_nsec / 1e9;
}

int main(void)
{
	char file[] = "/tmp/charsiu-npu-lock-test-XXXXXX";
	int p[2], fd = mkstemp(file);
	pid_t kid;
	double t0, waited;
	char c;

	if (fd < 0 || pipe(p))
		return perror("setup"), 2;
	close(fd);
	setenv("CHARSIU_NPU_LOCK_FILE", file, 1);
	kid = fork();
	if (kid == 0) {
		if (charsiu_npu_lock())
			_exit(3);
		if (write(p[1], "x", 1) != 1)
			_exit(3);
		usleep(600000);
		_exit(0);
	}
	if (read(p[0], &c, 1) != 1)
		return fprintf(stderr, "npu_lock: the child never locked\n"), 1;
	if (charsiu_npu_lock_holder(file) != kid)
		return fprintf(stderr, "npu_lock: holder %d, child %d\n",
			       charsiu_npu_lock_holder(file), (int)kid), 1;
	t0 = now();
	if (charsiu_npu_lock())
		return fprintf(stderr, "npu_lock: the parent's lock failed\n"), 1;
	waited = now() - t0;
	if (waited < 0.3)
		return fprintf(stderr, "npu_lock: did not wait (%.3f s) while "
			       "another process held the NPU\n", waited), 1;
	if (charsiu_npu_lock_holder(file) != getpid())
		return fprintf(stderr, "npu_lock: the file does not name the "
			       "new holder\n"), 1;
	t0 = now();
	if (charsiu_npu_lock() || now() - t0 > 0.05)
		return fprintf(stderr, "npu_lock: a second open in one process "
			       "waited on itself\n"), 1;
	waitpid(kid, NULL, 0);
	/* the switch off: a fresh process with CHARSIU_NPU_LOCK=0 while we hold it */
	kid = fork();
	if (kid == 0) {
		setenv("CHARSIU_NPU_LOCK", "0", 1);
		t0 = now();
		alarm(2);
		_exit(charsiu_npu_lock() == 0 && now() - t0 < 0.05 ? 0 : 1);
	}
	{
		int st;

		waitpid(kid, &st, 0);
		if (!WIFEXITED(st) || WEXITSTATUS(st))
			return fprintf(stderr, "npu_lock: CHARSIU_NPU_LOCK=0 "
				       "still locked\n"), 1;
	}
	unlink(file);
	printf("npu_lock: ok (waited %.2f s for the other process)\n", waited);
	return 0;
}

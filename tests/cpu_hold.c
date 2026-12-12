// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * CHARSIU_CPU_HOLD on a fake cpufreq tree, on a desk with no cpufreq at all.
 *
 * What it must do: raise every policy's scaling_min_freq to its max while
 * held, leave a policy already pinned by somebody else alone (and not give it
 * back, so a second charsiu cannot undo the first one's hold), skip what it
 * cannot write, ignore entries that are not policies, take nothing twice, and
 * put back exactly the value it found.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include "../src/cpuhold.h"

static int bad, n;
static volatile sig_atomic_t got_int;

static void own_int(int sig)
{
	(void)sig;
	got_int = 1;
}
static char root[128];

static void put(const char *pol, const char *file, const char *val, int mode)
{
	char p[320];

	snprintf(p, sizeof(p), "%s/%s", root, pol);
	mkdir(p, 0755);
	snprintf(p, sizeof(p), "%s/%s/%s", root, pol, file);
	chmod(p, 0644);
	FILE *f = fopen(p, "w");

	if (!f) {
		perror(p);
		exit(1);
	}
	fprintf(f, "%s\n", val);
	fclose(f);
	chmod(p, mode);
}

static void expect(const char *pol, const char *want, const char *what)
{
	char p[320], got[24];

	n++;
	snprintf(p, sizeof(p), "%s/%s/scaling_min_freq", root, pol);
	if (cpuhold_read(p, got, sizeof(got)) || strcmp(got, want)) {
		printf("FAIL %s: %s min %s, want %s\n", what, pol, got, want);
		bad++;
	}
}

int main(void)
{
	struct cpuhold h = { 0 };
	unsigned k;

	snprintf(root, sizeof(root), "/tmp/charsiu-cpuhold.%d", (int)getpid());
	mkdir(root, 0755);
	put("policy0", "scaling_max_freq", "2016000", 0644);
	put("policy0", "scaling_min_freq", "408000", 0644);
	put("policy4", "scaling_max_freq", "2208000", 0644);
	put("policy4", "scaling_min_freq", "408000", 0644);
	put("policy6", "scaling_max_freq", "2400000", 0644);   /* pinned already */
	put("policy6", "scaling_min_freq", "2400000", 0644);
	put("ondemand", "scaling_max_freq", "1", 0644);         /* not a policy */
	put("ondemand", "scaling_min_freq", "0", 0644);
	setenv("CHARSIU_CPUFREQ_ROOT", root, 1);

	/* first, before this process has installed anything: a child whose
	 * SIGINT handler is its own (charsiu_run's Ctrl-C) keeps the hold */
	{
		pid_t pid = fork();
		int st = 0;

		if (pid == 0) {
			struct cpuhold c = { 0 };
			char got[24];
			char p[400];

			signal(SIGINT, own_int);
			cpuhold_take(&c, 0);
			raise(SIGINT);
			snprintf(p, sizeof(p), "%s/policy0/scaling_min_freq", root);
			cpuhold_read(p, got, sizeof(got));
			_exit(strcmp(got, "2016000") ? 4 : 0);
		}
		waitpid(pid, &st, 0);
		n++;
		if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
			printf("FAIL a caller's SIGINT handler: the hold was given back (status %d)\n", st);
			bad++;
		}
		/* that child exited without a give: put the minimum back by hand */
		put("policy0", "scaling_min_freq", "408000", 0644);
		put("policy4", "scaling_min_freq", "408000", 0644);
	}


	k = cpuhold_take(&h, 0);
	n++;
	if (k != 2) {
		printf("FAIL take: raised %u policies, want 2\n", k);
		bad++;
	}
	expect("policy0", "2016000", "held");
	expect("policy4", "2208000", "held");
	expect("policy6", "2400000", "somebody else's pin");
	expect("ondemand", "0", "not a policy");

	/* a second take while held changes nothing and records nothing new */
	k = cpuhold_take(&h, 0);
	n++;
	if (k != 2) {
		printf("FAIL retake: %u, want 2\n", k);
		bad++;
	}

	cpuhold_give(&h);
	expect("policy0", "408000", "given back");
	expect("policy4", "408000", "given back");
	expect("policy6", "2400000", "a pin it did not take stays");
	n++;
	if (h.n) {
		printf("FAIL give: %u left\n", h.n);
		bad++;
	}

	/* a second charsiu that finds the first one's pin takes nothing */
	{
		struct cpuhold a = { 0 }, b = { 0 };

		cpuhold_take(&a, 0);
		k = cpuhold_take(&b, 0);
		n++;
		if (k != 0) {
			printf("FAIL second process: took %u\n", k);
			bad++;
		}
		cpuhold_give(&b);
		expect("policy4", "2208000", "the second one's close keeps the first one's pin");
		cpuhold_give(&a);
		expect("policy4", "408000", "the first one's close gives it back");
	}

	/* what it cannot write it skips (not under root: root writes anything) */
	if (geteuid() != 0) {
		put("policy4", "scaling_min_freq", "408000", 0444);
		k = cpuhold_take(&h, 0);
		n++;
		if (k != 1) {
			printf("FAIL read-only: raised %u, want 1\n", k);
			bad++;
		}
		expect("policy4", "408000", "read-only left alone");
		cpuhold_give(&h);
		expect("policy0", "408000", "given back after a partial take");
	}

	/*
	 * A PROCESS THAT DIES HOLDING IT GIVES IT BACK: a child takes the hold
	 * and is ended by SIGTERM (default action) and by SIGSEGV (a crash);
	 * the parent then reads the old minimum.
	 */
	{
		static const int sigs[] = { SIGTERM, SIGSEGV, SIGINT };
		unsigned i;

		for (i = 0; i < sizeof(sigs) / sizeof(sigs[0]); i++) {
			pid_t pid = fork();
			int st = 0;

			if (pid == 0) {
				struct cpuhold c = { 0 };

				cpuhold_take(&c, 0);
				raise(sigs[i]);
				_exit(3);
			}
			waitpid(pid, &st, 0);
			n++;
			if (!WIFSIGNALED(st) || WTERMSIG(st) != sigs[i]) {
				printf("FAIL signal %d: child status %d\n", sigs[i], st);
				bad++;
			}
			expect("policy0", "408000", "given back by a dying process");
			expect("policy4", "408000", "given back by a dying process");
		}
	}
	/* no tree at all: nothing taken, nothing printed as an error */
	setenv("CHARSIU_CPUFREQ_ROOT", "/nonexistent-charsiu-cpufreq", 1);
	n++;
	if (cpuhold_take(&h, 0) != 0) {
		printf("FAIL no tree\n");
		bad++;
	}

	{
		char cmd[320];

		snprintf(cmd, sizeof(cmd), "chmod -R u+w %s; rm -rf %s", root, root);
		if (system(cmd))
			bad++;
	}
	printf("cpu_hold: %d of %d %s\n", n - bad, n, bad ? "FAILED" : "ok");
	return bad ? 1 : 0;
}

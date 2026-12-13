// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#ifndef CHARSIU_CPUHOLD_H
#define CHARSIU_CPUHOLD_H
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/*
 * CHARSIU_CPU_HOLD: THE CPU CLOCK, HELD AT ITS MAXIMUM WHILE THE NPU IS OPEN.
 * ON by default (r487: text exact, decode +2..8% on both SoCs);
 * CHARSIU_CPU_HOLD=0 leaves the clock to the governor.
 *
 * Every cpufreq policy's scaling_min_freq is raised to its scaling_max_freq
 * for as long as the hold is, and given back at idle and at close. That is
 * the `performance` governor for the duration of a request without touching
 * the governor: on Armbian a governor switch loses the boot's ondemand tuning
 * (io_is_busy=1, up_threshold=25, sampling_down_factor=10, sampling_rate
 * 200000) and every later run gets the kernel's defaults, which r458
 * measured at -15% of decode and +9% of prompt time against performance on
 * the TaishanPi 3M. The RK3588 NPU's devfreq min_freq hold (npu3588.c
 * clock_hold) is the same shape.
 *
 * min_freq is root's; etc/udev/62-charsiu-cpufreq.rules (installed by
 * charsiu-install.sh and the .deb) gives it to the render group. Without
 * write access the hold does not happen and one line says so, once a
 * process. A policy already pinned (min == max) is left alone and not given
 * back, so a second charsiu does not undo the first one's hold.
 *
 * GIVEN BACK ON THE WAY OUT, NOT ONLY AT CLOSE. The first take installs a
 * handler for the signals that end the process (INT, TERM, HUP, QUIT when
 * they are at their default, and SEGV, BUS, ILL, FPE, ABRT always): it
 * writes every held policy's old minimum back with open/write/close, which
 * are async-signal-safe, then runs whatever handler was there before (the
 * crash note in device.c) or the default action. A handler the caller
 * installed for INT (charsiu_run's Ctrl-C stops a reply) is chained without
 * giving anything back, because that process lives on and closes normally.
 * SIGKILL cannot be caught: the pin then stays until reboot or until root
 * writes the old value back (charsiu-doctor names the pinned policies). A
 * pinned minimum costs idle power and heat, not correctness.
 *
 * WALK THE DIRECTORY, as overlap.h does for the regulator: policy numbers are
 * the first CPU of each cluster (0 and 4 on the RK3576 and RK3588, 0, 4 and 6
 * on the RK3588's three clusters), and a list of guesses is wrong on the next
 * SoC. CHARSIU_CPUFREQ_ROOT replaces /sys/devices/system/cpu/cpufreq so
 * tests/cpu_hold.c can walk a fake tree on a desk with no cpufreq at all.
 */
#define CPUHOLD_MAX 8

struct cpuhold {
	unsigned n;
	struct { char path[320]; char was[24]; } p[CPUHOLD_MAX];
};

/*
 * Every policy any hold in this process raised, for the signal path: fixed
 * arrays, no allocation, read by the handler without locks (a take or give
 * racing a fatal signal can at worst write one value twice).
 */
static struct {
	volatile sig_atomic_t used[CPUHOLD_MAX];
	char path[CPUHOLD_MAX][320];
	char was[CPUHOLD_MAX][24];
} cpuhold_reg;

static const int cpuhold_sigs[] = {
	SIGINT, SIGTERM, SIGHUP, SIGQUIT, SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT,
};
static struct sigaction cpuhold_old[sizeof(cpuhold_sigs) / sizeof(cpuhold_sigs[0])];

/* async-signal-safe: write back every registered minimum */
static void cpuhold_restore_all(void)
{
	unsigned i;

	for (i = 0; i < CPUHOLD_MAX; i++) {
		int fd;

		if (!cpuhold_reg.used[i])
			continue;
		fd = open(cpuhold_reg.path[i], O_WRONLY | O_TRUNC);
		if (fd >= 0) {
			if (write(fd, cpuhold_reg.was[i],
				  strlen(cpuhold_reg.was[i])) < 0) {
				/* nothing more a handler can do */
			}
			close(fd);
		}
		cpuhold_reg.used[i] = 0;
	}
}

static void cpuhold_on_signal(int sig)
{
	unsigned i;

	for (i = 0; i < sizeof(cpuhold_sigs) / sizeof(cpuhold_sigs[0]); i++) {
		if (cpuhold_sigs[i] != sig)
			continue;
		if (cpuhold_old[i].sa_handler == SIG_DFL) {
			cpuhold_restore_all();
			signal(sig, SIG_DFL);
			raise(sig);
			return;
		}
		/* a caller's own handler: it decides whether the process ends.
		 * The fatal ones end it whatever their handler does. */
		if (sig == SIGSEGV || sig == SIGBUS || sig == SIGILL ||
		    sig == SIGFPE || sig == SIGABRT)
			cpuhold_restore_all();
		if (cpuhold_old[i].sa_handler != SIG_IGN)
			cpuhold_old[i].sa_handler(sig);
		return;
	}
}

static void cpuhold_signals(void)
{
	static int done;
	unsigned i;

	if (done)
		return;
	done = 1;
	for (i = 0; i < sizeof(cpuhold_sigs) / sizeof(cpuhold_sigs[0]); i++) {
		struct sigaction sa;

		if (sigaction(cpuhold_sigs[i], NULL, &cpuhold_old[i]) ||
		    (cpuhold_old[i].sa_flags & SA_SIGINFO) ||
		    cpuhold_old[i].sa_handler == SIG_IGN)
			continue;
		memset(&sa, 0, sizeof(sa));
		sa.sa_handler = cpuhold_on_signal;
		sigemptyset(&sa.sa_mask);
		sigaction(cpuhold_sigs[i], &sa, NULL);
	}
}

static void cpuhold_register(const char *path, const char *was)
{
	unsigned i;

	for (i = 0; i < CPUHOLD_MAX; i++)
		if (!cpuhold_reg.used[i]) {
			snprintf(cpuhold_reg.path[i], sizeof(cpuhold_reg.path[i]),
				 "%s", path);
			snprintf(cpuhold_reg.was[i], sizeof(cpuhold_reg.was[i]),
				 "%s", was);
			cpuhold_reg.used[i] = 1;
			return;
		}
}

static void cpuhold_unregister(const char *path)
{
	unsigned i;

	for (i = 0; i < CPUHOLD_MAX; i++)
		if (cpuhold_reg.used[i] && !strcmp(cpuhold_reg.path[i], path))
			cpuhold_reg.used[i] = 0;
}

static int cpuhold_read(const char *path, char *buf, size_t n)
{
	FILE *f = fopen(path, "r");
	size_t len;

	if (!f)
		return -1;
	len = fread(buf, 1, n - 1, f);
	fclose(f);
	buf[len] = 0;
	while (len && (buf[len - 1] == '\n' || buf[len - 1] == ' '))
		buf[--len] = 0;
	return len ? 0 : -1;
}

static int cpuhold_write(const char *path, const char *val)
{
	FILE *f = fopen(path, "w");
	int ok;

	if (!f)
		return -errno;
	ok = fputs(val, f) >= 0;
	ok = (fclose(f) == 0) && ok;
	return ok ? 0 : -EIO;
}

static const char *cpuhold_root(void)
{
	const char *r = getenv("CHARSIU_CPUFREQ_ROOT");

	return r && *r ? r : "/sys/devices/system/cpu/cpufreq";
}

/*
 * How many policies it raised. say 0: silent; 1: one line, once a process,
 * when a policy could not be raised; 2: also one line per policy raised.
 */
static unsigned cpuhold_take(struct cpuhold *h, int say)
{
	const char *root = cpuhold_root();
	DIR *d;
	struct dirent *e;

	if (h->n)
		return h->n;
	d = opendir(root);
	if (!d)
		return 0;
	while ((e = readdir(d)) && h->n < CPUHOLD_MAX) {
		char p[320], maxf[24], minf[24];
		int err;

		if (strncmp(e->d_name, "policy", 6) ||
		    strlen(root) + strlen(e->d_name) + 24 > sizeof(p))
			continue;
		snprintf(p, sizeof(p), "%s/%s/scaling_max_freq", root, e->d_name);
		if (cpuhold_read(p, maxf, sizeof(maxf)))
			continue;
		snprintf(p, sizeof(p), "%s/%s/scaling_min_freq", root, e->d_name);
		if (cpuhold_read(p, minf, sizeof(minf)) || !strcmp(minf, maxf))
			continue;
		err = cpuhold_write(p, maxf);
		if (err) {
			static int said;

			if (say && !said++)
				fprintf(stderr, "charsiu: the CPU clock stays "
					"with the governor (%s: %s; the "
					"62-charsiu-cpufreq udev rule gives it to "
					"group render; CHARSIU_CPU_HOLD=0 to stop "
					"trying)\n", p, strerror(-err));
			continue;
		}
		cpuhold_signals();
		cpuhold_register(p, minf);
		snprintf(h->p[h->n].path, sizeof(h->p[0].path), "%s", p);
		snprintf(h->p[h->n].was, sizeof(h->p[0].was), "%s", minf);
		h->n++;
		if (say > 1)
			fprintf(stderr, "charsiu: CPU clock held at %s kHz on %s "
				"while the NPU is open (min was %s; "
				"CHARSIU_CPU_HOLD=0 leaves it to the governor)\n",
				maxf, e->d_name, minf);
	}
	closedir(d);
	return h->n;
}

static void cpuhold_give(struct cpuhold *h)
{
	while (h->n) {
		h->n--;
		cpuhold_write(h->p[h->n].path, h->p[h->n].was);
		cpuhold_unregister(h->p[h->n].path);
	}
}
#endif

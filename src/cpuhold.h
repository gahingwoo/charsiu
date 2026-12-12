// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
#ifndef CHARSIU_CPUHOLD_H
#define CHARSIU_CPUHOLD_H
#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * CHARSIU_CPU_HOLD=1: THE CPU CLOCK, HELD AT ITS MAXIMUM WHILE THE NPU IS OPEN.
 * OFF by default.
 *
 * Every cpufreq policy's scaling_min_freq is raised to its scaling_max_freq
 * for as long as the hold is, and given back at idle and at close. That is
 * the `performance` governor for the duration of a request without touching
 * the governor: on Armbian a governor switch loses the boot's ondemand tuning
 * (io_is_busy=1, up_threshold=25, sampling_down_factor=10, sampling_rate
 * 200000) and every later run gets the kernel's defaults, which r458
 * measured at -15% of decode and +9% of prompt time against performance on
 * the TaishanPi 3M. Against Armbian's tuned ondemand the same round read
 * about +3 to +6% of decode for performance, inside the arms' spreads, so
 * this is a kit arm, not a default. The RK3588 NPU's devfreq min_freq hold
 * (npu3588.c clock_hold) is the same shape.
 *
 * min_freq is root's; etc/udev/62-charsiu-cpufreq.rules gives it to the
 * render group, and without write access this says so once and runs on. A
 * policy already pinned (min == max) is left alone and not given back, so a
 * second charsiu does not undo the first one's hold. A process killed with
 * SIGKILL leaves the pin up until root writes the old value back; the hold
 * prints what it found so that value is on the screen.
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

/* how many policies it raised; say != 0 prints one line per policy */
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
			if (say)
				fprintf(stderr, "charsiu: CHARSIU_CPU_HOLD could "
					"not raise %s (%s); the governor keeps "
					"that clock (62-charsiu-cpufreq.rules "
					"gives it to the render group)\n", p,
					strerror(-err));
			continue;
		}
		snprintf(h->p[h->n].path, sizeof(h->p[0].path), "%s", p);
		snprintf(h->p[h->n].was, sizeof(h->p[0].was), "%s", minf);
		h->n++;
		if (say)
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
	}
}
#endif

// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * The SoC guard, on fake sysfs trees.
 *
 * charsiu_open() must refuse anything but an rk3576 and charsiu_open_rk3588()
 * anything but an rk3588, because rocket runs whichever stream it is handed and
 * the wrong one times out every job. Neither side can be watched on the desk
 * with a real NPU, so the detection reads a root this test builds, and the
 * guard is told apart from the open by CHARSIU_ACCEL=/dev/null: an open the
 * guard let through returns a device (its first buffer fails, which the open
 * does not check), and one the guard stopped returns NULL before any open.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "charsiu.h"

static char base[256];
static int fails;

/* write `len` bytes (NULs included) to base/case/rel, making the directories */
static void put(const char *cs, const char *rel, const char *data, size_t len)
{
	char path[600], *p;
	FILE *f;

	snprintf(path, sizeof(path), "%s/%s/%s", base, cs, rel);
	for (p = path + strlen(base) + 1; (p = strchr(p, '/')); p++) {
		*p = '\0';
		mkdir(path, 0755);
		*p = '/';
	}
	f = fopen(path, "wb");
	if (!f || fwrite(data, 1, len, f) != len) {
		perror(path);
		exit(2);
	}
	fclose(f);
}

#define PUT(cs, rel, lit) put(cs, rel, lit, sizeof(lit) - 1)
#define CORE "sys/bus/platform/drivers/rocket/27700000.npu/of_node/compatible"
#define CORE88 "sys/bus/platform/drivers/rocket/fdab0000.npu/of_node/compatible"
#define BOARD "proc/device-tree/compatible"

static void want(const char *cs, enum charsiu_soc expect)
{
	char root[300], what[700];
	enum charsiu_soc got;

	snprintf(root, sizeof(root), "%s/%s", base, cs);
	got = charsiu_soc_detect(root, what, sizeof(what));
	printf("  %-14s %-24s %s\n", cs, charsiu_soc_name(got),
	       got == expect ? "ok" : "WRONG");
	if (got != expect) {
		printf("      wanted %s; %s\n", charsiu_soc_name(expect), what);
		fails++;
	}
}

static void want_open(const char *cs, int rk3588_side, int expect_open)
{
	char root[300];
	struct charsiu_device *d;

	snprintf(root, sizeof(root), "%s/%s", base, cs);
	setenv("CHARSIU_SOC_ROOT", root, 1);
	/* 2: the RK356x open */
	d = rk3588_side == 2 ? charsiu_open_rk356x(NULL) :
	    rk3588_side ? charsiu_open_rk3588(NULL) : charsiu_open(NULL);
	printf("  %-14s %-20s %-8s %s\n", cs,
	       rk3588_side == 2 ? "charsiu_open_rk356x" :
	       rk3588_side ? "charsiu_open_rk3588" : "charsiu_open",
	       d ? "opens" : "refuses", !!d == expect_open ? "ok" : "WRONG");
	if (!!d != expect_open)
		fails++;
	charsiu_close(d);
}

int main(void)
{
	char cmd[300];

	snprintf(base, sizeof(base), "%s/soc_guard.XXXXXX",
		 getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp");
	if (!mkdtemp(base)) {
		perror("mkdtemp");
		return 2;
	}

	PUT("core3576", CORE, "rockchip,rk3576-rknn-core\0");
	PUT("core3588", CORE88, "rockchip,rk3588-rknn-core\0");
	/* a core the guard does not know beats a board that says rk3576 */
	PUT("core-other", CORE, "rockchip,rk3562-rknn-core\0");
	PUT("core-other", BOARD, "radxa,rock-4d\0rockchip,rk3576\0");
	/* the RK3566/RK3568 core, and a TaishanPi 1M board with rocket not bound */
	PUT("core356x", CORE, "rockchip,rk3568-rknn-core\0");
	PUT("board3566", BOARD, "lckfb,tspi-rk3566\0rockchip,rk3566\0");
	/* rocket loaded, no core bound: the driver directory has only files */
	PUT("board3576", "sys/bus/platform/drivers/rocket/uevent", "");
	PUT("board3576", BOARD, "radxa,rock-4d\0rockchip,rk3576\0");
	PUT("board3588s", BOARD, "friendlyarm,nanopi-r6s\0rockchip,rk3588s\0");
	/* an exact entry, not a prefix: rk35760 is not rk3576 */
	PUT("board-near", BOARD, "vendor,board\0rockchip,rk35760\0");
	PUT("empty", "sys/.keep", "");

	printf("soc_guard: detection\n");
	want("core3576", CHARSIU_SOC_RK3576);
	want("core3588", CHARSIU_SOC_RK3588);
	want("core-other", CHARSIU_SOC_OTHER);
	want("core356x", CHARSIU_SOC_RK356X);
	want("board3566", CHARSIU_SOC_RK356X);
	want("board3576", CHARSIU_SOC_RK3576);
	want("board3588s", CHARSIU_SOC_RK3588);
	want("board-near", CHARSIU_SOC_OTHER);
	want("empty", CHARSIU_SOC_UNKNOWN);

	printf("soc_guard: the two opens (CHARSIU_ACCEL=/dev/null)\n");
	unsetenv("CHARSIU_SOC");
	setenv("CHARSIU_ACCEL", "/dev/null", 1);
	want_open("core3576", 0, 1);
	want_open("core3576", 1, 0);
	want_open("core3588", 0, 0);
	want_open("core3588", 1, 1);
	want_open("core-other", 0, 0);
	want_open("core-other", 1, 0);
	want_open("core-other", 2, 0);
	want_open("core356x", 0, 0);
	want_open("core356x", 1, 0);
	want_open("core356x", 2, 1);
	want_open("core3588", 2, 0);
	want_open("empty", 0, 0);
	setenv("CHARSIU_SOC", "rk3576", 1);
	printf("  and with CHARSIU_SOC=rk3576:\n");
	want_open("core3588", 0, 1);
	want_open("core3588", 1, 0);
	unsetenv("CHARSIU_SOC");

	snprintf(cmd, sizeof(cmd), "rm -rf '%s'", base);
	if (system(cmd))
		fprintf(stderr, "soc_guard: could not remove %s\n", base);
	printf("soc_guard: %s\n", fails ? "FAILED" : "every case as expected");
	return fails ? 1 : 0;
}

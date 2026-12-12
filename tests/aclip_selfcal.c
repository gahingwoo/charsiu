// SPDX-License-Identifier: GPL-2.0-or-later
/*
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 *
 * The self-made int4 step table's plumbing, with no model (src/aclipcal.c):
 * where the table goes, what a table sealed to a file looks like, and every
 * way charsiu_aclip_selfcal decides -- desk run, table already made, opted
 * out, wrong group, calibrator that works, calibrator that fails. The
 * calibrator is a stand-in shell script (CHARSIU_CALIBRATE): the real one's
 * exactness is tests/host_selfcal.sh's job, on real models.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "charsiu_llm.h"

static int fails;

#define CHECK(c, ...) do { if (!(c)) { fails++; \
	fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
	fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } } while (0)

static void put(const char *path, const void *b, size_t n)
{
	FILE *f = fopen(path, "wb");

	if (!f || fwrite(b, 1, n, f) != n) {
		perror(path);
		exit(2);
	}
	fclose(f);
}

static void table(const char *path, const char *text)
{
	FILE *f = fopen(path, "wb");
	unsigned tl = (unsigned)strlen(text);

	fwrite("CSACLIP2", 1, 8, f);
	fwrite(&tl, 4, 1, f);
	fwrite(text, 1, tl, f);
	fclose(f);
}

static void clear_env(void)
{
	unsetenv("CHARSIU_NPU");
	unsetenv("CHARSIU_NPU_W4_ACLIP");
	unsetenv("CHARSIU_ACLIP_SELFCAL");
	unsetenv("CHARSIU_NPU_W4_GROUP");
	unsetenv("CHARSIU_NPU_KMAX");
	unsetenv("CHARSIU_NPU3588_W4");
}

int main(void)
{
	char dir[] = "/tmp/aclip_selfcal.XXXXXX";
	char model[256], md5[33], p[512], want[512], text[256], cal[512];
	const char *a;

	if (!mkdtemp(dir)) {
		perror("mkdtemp");
		return 2;
	}
	/* 1. where the table goes */
	setenv("HOME", "/h", 1);
	unsetenv("XDG_CACHE_HOME");
	unsetenv("CHARSIU_ACLIP_DIR");
	CHECK(!charsiu_aclip_cache_path("/m/x.gguf", "abc", p, sizeof(p)) &&
	      !strcmp(p, "/h/.cache/charsiu/aclip/x.gguf.abc.aclip"), "%s", p);
	setenv("XDG_CACHE_HOME", "/c", 1);
	CHECK(!charsiu_aclip_cache_path("x.gguf", "abc", p, sizeof(p)) &&
	      !strcmp(p, "/c/charsiu/aclip/x.gguf.abc.aclip"), "%s", p);
	setenv("CHARSIU_ACLIP_DIR", "/d", 1);
	CHECK(!charsiu_aclip_cache_path("/m/x.gguf", "abc", p, sizeof(p)) &&
	      !strcmp(p, "/d/x.gguf.abc.aclip"), "%s", p);
	CHECK(charsiu_aclip_cache_path("/m/x.gguf", "abc", p, 8), "short");
	unsetenv("CHARSIU_ACLIP_DIR");

	/* a "model": its md5 is all charsiu_aclip_selfcal reads of it */
	snprintf(model, sizeof(model), "%s/m.gguf", dir);
	put(model, "not really a gguf\n", 18);
	setenv("XDG_CACHE_HOME", dir, 1);
	CHECK(!charsiu_model_md5(model, md5) && strlen(md5) == 32, "md5");

	/* 2. sealed to a file: magic, md5 and size all have to agree */
	snprintf(p, sizeof(p), "%s/t.aclip", dir);
	snprintf(text, sizeof(text), "md5=%s size=18 model=m.gguf tensors=1",
		 md5);
	table(p, text);
	CHECK(!charsiu_aclip_sealed_for(p, md5, 18), "match");
	CHECK(charsiu_aclip_sealed_for(p, md5, 19), "size");
	CHECK(charsiu_aclip_sealed_for(p, "00000000000000000000000000000000",
				       18), "md5");
	put(p, "CSACLIP1\0\0\0\0", 12);
	CHECK(charsiu_aclip_sealed_for(p, md5, 18), "magic");
	CHECK(charsiu_aclip_sealed_for("/nonexistent", md5, 18), "missing");

	/* 3. the hook */
	charsiu_aclip_cache_path(model, md5, want, sizeof(want));

	clear_env();            /* the desk: CHARSIU_NPU unset, nothing */
	charsiu_aclip_selfcal(model);
	CHECK(!getenv("CHARSIU_NPU_W4_ACLIP"), "desk run chose steps");

	setenv("CHARSIU_NPU", "1", 1);
	setenv("CHARSIU_ACLIP_SELFCAL", "0", 1);        /* opted out */
	charsiu_aclip_selfcal(model);
	CHECK(!getenv("CHARSIU_NPU_W4_ACLIP"), "opt-out chose steps");

	clear_env();
	setenv("CHARSIU_NPU", "1", 1);
	setenv("CHARSIU_NPU_W4_GROUP", "2048", 1);      /* a table is 1024 */
	setenv("CHARSIU_CALIBRATE", "/bin/false", 1);
	charsiu_aclip_selfcal(model);
	CHECK(!getenv("CHARSIU_NPU_W4_ACLIP"), "group 2048 chose steps");

	/* an RK3588 not on int4 (no CHARSIU_NPU3588_W4): nothing to make */
	clear_env();
	setenv("CHARSIU_NPU", "1", 1);
	setenv("CHARSIU_SOC", "rk3588", 1);
	charsiu_aclip_selfcal(model);
	CHECK(!getenv("CHARSIU_NPU_W4_ACLIP"), "rk3588 w8a8 chose steps");
	unsetenv("CHARSIU_SOC");

	/* a calibrator that fails: plain steps, no table */
	clear_env();
	setenv("CHARSIU_NPU", "1", 1);
	charsiu_aclip_selfcal(model);
	CHECK(!getenv("CHARSIU_NPU_W4_ACLIP"), "failed calibrator chose");
	CHECK(access(want, F_OK), "failed calibrator left a table");

	/* a calibrator that writes a table for the wrong file: refused */
	snprintf(cal, sizeof(cal), "%s/cal.sh", dir);
	snprintf(text, sizeof(text), "#!/bin/sh\nmkdir -p \"$(dirname \"$3\")\""
		 "\nprintf 'CSACLIP2\\056\\0\\0\\0md5=%032d size=18 x' > \"$3\""
		 "\n", 0);
	put(cal, text, strlen(text));
	chmod(cal, 0755);
	setenv("CHARSIU_CALIBRATE", cal, 1);
	charsiu_aclip_selfcal(model);
	CHECK(!getenv("CHARSIU_NPU_W4_ACLIP"), "wrong-file table taken");
	unlink(want);

	/* a calibrator that works: "MODEL -o OUT", a table sealed to MODEL */
	snprintf(text, sizeof(text), "#!/bin/sh\n[ \"$2\" = -o ] || exit 9\n"
		 "mkdir -p \"$(dirname \"$3\")\"\n"
		 "h=\"md5=$(md5sum < \"$1\" | cut -c1-32) size=18 x\"\n"
		 "{ printf 'CSACLIP2'; printf '\\056\\0\\0\\0'; printf '%%s' "
		 "\"$h\"; } > \"$3\"\n");
	put(cal, text, strlen(text));
	charsiu_aclip_selfcal(model);
	a = getenv("CHARSIU_NPU_W4_ACLIP");
	CHECK(a && !strcmp(a, want), "made table not taken (%s)", a ? a : "-");

	/* and the next load takes it without running anything */
	clear_env();
	setenv("CHARSIU_NPU", "1", 1);
	setenv("CHARSIU_CALIBRATE", "/bin/false", 1);
	charsiu_aclip_selfcal(model);
	a = getenv("CHARSIU_NPU_W4_ACLIP");
	CHECK(a && !strcmp(a, want), "kept table not taken (%s)", a ? a : "-");

	{
		char cmd[600];

		snprintf(cmd, sizeof(cmd), "rm -rf '%s'", dir);
		if (system(cmd)) { /* best effort */ }
	}
	if (fails) {
		fprintf(stderr, "aclip_selfcal: %d FAILED\n", fails);
		return 1;
	}
	printf("aclip_selfcal: cache path, sealing and the selfcal hook OK\n");
	return 0;
}

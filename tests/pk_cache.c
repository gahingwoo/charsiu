// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
//
// The packed weight cache (<model>.wq.pk, src/npudev.c) next to codes that are
// already cached. A .pk with another key -- another program, build or setting
// wrote it -- has to be written again while the .wq is only read: it used to be
// opened and dropped at the first slice, on every start. And the variables the
// scripts and charsiu_serve set must not make another key, or the two programs
// rewrite the file by turns. No NPU: the code cache's state is a stub.
#define _GNU_SOURCE
#include <stdio.h>
#include <sys/types.h>

static int fake_state;
static int stub_state(void) { return fake_state; }
static const void *stub_ident(size_t *len) { *len = 5; return "codes"; }
static void stub_nothing(void) { }
#define npu_wcache_state stub_state
#define npu_wcache_ident stub_ident
#define npu_wcache_advise_random stub_nothing
#define npu_wcache_done stub_nothing
#include "../src/npudev.c"

static int fails;

static void want(const char *what, int ok)
{
	printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
	fails += !ok;
}

/* one start: read the two slices, pack what is not there. Returns the hits. */
static unsigned long start(int state)
{
	static unsigned char w[2][64], c[2][32], rw[64], rc[32];
	struct npu_tensor t = { 0 };
	unsigned long hits;

	snprintf(t.name, sizeof(t.name), "blk.0.attn_q.weight");
	memset(&pk, 0, sizeof(pk));
	fake_state = state;
	for (unsigned i = 0; i < 2; i++) {
		memset(w[i], (int)(i + 1), 40);
		memset(c[i], (int)(i + 7), 20);
		memset(rw, 0, sizeof(rw));
		memset(rc, 0, sizeof(rc));
		if (pk_reading() && pk_take(&t, i, 1, 0, 64, 4, 64, 32, rw, rc) > 0) {
			if (memcmp(rw, w[i], 64) || memcmp(rc, c[i], 32))
				want("the bytes read are the bytes written", 0);
			continue;
		}
		pk_put(&t, i, 1, 0, 64, 4, w[i], 64, c[i], 32);
	}
	hits = pk.hits;
	pk_atexit();
	return hits;
}

int main(void)
{
	char dir[] = "/tmp/pk_cache.XXXXXX", path[64], pkf[80];

	if (!mkdtemp(dir)) { perror("mkdtemp"); return 2; }
	snprintf(path, sizeof(path), "%s/m.wq", dir);
	snprintf(pkf, sizeof(pkf), "%s.pk", path);
	setenv("CHARSIU_NPU_CACHE", path, 1);

	want("a first start packs both slices", start(2) == 0);
	want("the next reads both", start(1) == 2);
	setenv("CHARSIU_MODEL", "x.gguf", 1);
	setenv("CHARSIU_NPU_SMALL_M", "32", 1);
	setenv("CHARSIU_ATTN_NPU_MB", "123", 1);
	setenv("CHARSIU_ACCURATE", "1", 1);
	want("a variable that packs nothing keeps the file", start(1) == 2);
	setenv("CHARSIU_NPU_MAXN", "4096", 1);
	want("one that may does not", start(1) == 0);
	want("and the file was written again beside cached codes", start(1) == 2);
	fake_state = 0;
	want("no code cache, no packed one", start(0) == 0);
	remove(pkf);
	rmdir(dir);
	printf("pk_cache: %s\n", fails ? "FAILED" : "ok");
	return fails != 0;
}

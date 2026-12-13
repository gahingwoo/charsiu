// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * A MAPPED CACHE SURVIVES ANOTHER PROCESS REWRITING IT.
 *
 * The code cache is read through a mapping and tensors keep pointers into it
 * (t->q_mapped). If another process truncated or overwrote that file in
 * place, the first touch of a page past the new end would kill this one with
 * SIGBUS. The writer therefore writes a temporary file and renames it over
 * the cache. This drives exactly that:
 *
 *   1. write a cache of four 256 x 1024 tensors, hand it back (committed);
 *   2. process A reads it: four hits, every q mapped; checksum each q;
 *   3. process B (forked) opens the same path under another stamp, which
 *      forces a rewrite, builds only ONE tensor, so the new file is much
 *      smaller than the old one, and exits;
 *   4. A then reads every byte of every mapped q: no fault, same checksums;
 *      and the file at the path is B's (smaller), so the rewrite happened.
 *
 * Before the rename the rewrite was fopen(path, "wb"), which truncates the
 * inode A has mapped: step 4 died with SIGBUS.
 */

#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "charsiu.h"
#include "charsiu_llm.h"

#define NT 4
#define N 256
#define K 1024

static float data[NT][N * K];

static void mkw(struct gguf_tensor *w, int i, float scale)
{
	memset(w, 0, sizeof(*w));
	snprintf(w->name, sizeof(w->name), "blk.%d.ffn_up.weight", i);
	w->n_dims = 2;
	w->ne[0] = K;
	w->ne[1] = N;
	w->ne[2] = w->ne[3] = 1;
	w->type = GGML_F32;
	for (size_t j = 0; j < (size_t)N * K; j++)
		data[i][j] = scale * (float)((int)((j * 2654435761u + i * 97u) % 2001u) - 1000) / 1000.0f;
	w->data = data[i];
	w->nbytes = (uint64_t)N * K * sizeof(float);
}

size_t npu_q_stride_t(const struct npu_tensor *t);

static uint64_t sum_q(const struct npu_tensor *t)
{
	const unsigned char *p = (const unsigned char *)t->q;
	size_t bytes = (size_t)t->n * npu_q_stride_t(t);
	uint64_t h = 1469598103934665603ull;

	for (size_t i = 0; i < bytes; i++)
		h = (h ^ p[i]) * 1099511628211ull;
	return h;
}

int main(void)
{
	char dir[] = "/tmp/charsiu-wcache-remap.XXXXXX";
	char path[256];
	static struct npu_tensor t[NT];
	struct gguf_tensor w[NT];
	uint64_t h[NT];
	struct stat a, b;
	int bad = 0, st;
	pid_t pid;

	if (!mkdtemp(dir)) {
		perror("mkdtemp");
		return 2;
	}
	snprintf(path, sizeof(path), "%s/m.wq", dir);
	setenv("CHARSIU_DIAG", "0", 1);

	/* 1. write it */
	charsiu_wcache_use(path, "stamp-one");
	for (int i = 0; i < NT; i++) {
		struct npu_tensor tw;

		memset(&tw, 0, sizeof(tw));
		mkw(&w[i], i, 1.0f);
		if (npu_tensor_build(&tw, &w[i]) < 0) {
			fprintf(stderr, "wcache_remap: build failed\n");
			return 2;
		}
		npu_tensor_free(&tw);
	}
	charsiu_wcache_use(NULL, NULL);
	if (stat(path, &a)) {
		fprintf(stderr, "wcache_remap: the cache was not committed\n");
		return 1;
	}

	/* 2. A maps it */
	charsiu_wcache_use(path, "stamp-one");
	for (int i = 0; i < NT; i++) {
		if (npu_tensor_build(&t[i], &w[i]) < 0 || !t[i].q_mapped) {
			fprintf(stderr, "wcache_remap: tensor %d not mapped\n", i);
			return 1;
		}
		h[i] = sum_q(&t[i]);
	}

	/* 3. B rewrites the same path, smaller */
	pid = fork();
	if (pid == 0) {
		struct npu_tensor tb;
		struct gguf_tensor wb;

		charsiu_wcache_use(path, "stamp-two");
		memset(&tb, 0, sizeof(tb));
		mkw(&wb, 0, 0.5f);
		if (npu_tensor_build(&tb, &wb) < 0)
			_exit(3);
		charsiu_wcache_use(NULL, NULL);
		_exit(0);
	}
	if (pid < 0 || waitpid(pid, &st, 0) != pid || !WIFEXITED(st) ||
	    WEXITSTATUS(st)) {
		fprintf(stderr, "wcache_remap: the rewriting process failed\n");
		return 1;
	}
	if (stat(path, &b) || b.st_size >= a.st_size || b.st_ino == a.st_ino) {
		fprintf(stderr, "wcache_remap: the file was not replaced "
			"(%lld -> %lld bytes)\n", (long long)a.st_size,
			(long long)b.st_size);
		bad = 1;
	}

	/* 4. every page of A's mapping, after the rewrite */
	for (int i = 0; i < NT; i++)
		if (sum_q(&t[i]) != h[i]) {
			fprintf(stderr, "wcache_remap: tensor %d changed under "
				"its mapping\n", i);
			bad = 1;
		}
	{
		char cmd[300];

		snprintf(cmd, sizeof(cmd), "rm -rf %s", dir);
		if (system(cmd))
			bad = 1;
	}
	if (!bad)
		printf("wcache_remap: %d mapped tensors read whole after another "
		       "process rewrote the cache (%lld -> %lld bytes, new inode)\n",
		       NT, (long long)a.st_size, (long long)b.st_size);
	return bad;
}

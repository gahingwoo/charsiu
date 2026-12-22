// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * gguf_open against tensor headers whose sizes do not fit in 64 bits.
 *
 * The shape and the offset are 64-bit values out of a downloaded file. If
 * their product or sum wraps, a tensor far larger than the file passes the
 * "runs past the end" check, and the first row read outside the mapping is a
 * segfault. Each case is a whole one-tensor file; the good ones are the
 * control, so a parser that refuses everything fails here too.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "charsiu_llm.h"

#define DATA 1024	/* bytes of tensor data in every file */

static const struct tcase {
	const char *what;
	uint32_t type, n_dims;
	uint64_t ne[4], offset;
	int opens;
} cases[] = {
	{ "f32 16x16, fills the data", GGML_F32, 2, { 16, 16 }, 0, 1 },
	{ "q4_0 32x4 at offset 32", GGML_Q4_0, 2, { 32, 4 }, 32, 1 },
	{ "q8_0 32x1, 1-D", GGML_Q8_0, 1, { 32 }, 0, 1 },
	{ "one row past the end", GGML_F32, 2, { 16, 17 }, 0, 0 },
	{ "32 x 2^59 elements wrap to 0", GGML_Q4_0, 2,
	  { 32, 1ull << 59 }, 0, 0 },
	{ "32 x (2^59 + 1) elements wrap to 32", GGML_Q4_0, 2,
	  { 32, (1ull << 59) + 1 }, 0, 0 },
	{ "four dims of 2^16 wrap to 0", GGML_F32, 4,
	  { 1 << 16, 1 << 16, 1 << 16, 1 << 16 }, 0, 0 },
	{ "2^62 + 8 f32 elements fit, their bytes wrap to 32", GGML_F32, 1,
	  { (1ull << 62) + 8 }, 0, 0 },
	{ "offset + size wraps to 0", GGML_F32, 1, { 8 }, -32ull, 0 },
	{ "offset past the end, size 0 type", 9999, 1, { 8 }, -32ull, 0 },
	{ "a row that is half a block", GGML_Q4_0, 2, { 16, 2 }, 0, 0 },
};

static void put(FILE *f, const void *p, size_t n)
{
	if (fwrite(p, 1, n, f) != n) {
		perror("write");
		exit(2);
	}
}

static void put32(FILE *f, uint32_t v) { put(f, &v, 4); }
static void put64(FILE *f, uint64_t v) { put(f, &v, 8); }

static void write_file(const char *path, const struct tcase *t)
{
	static const uint8_t zero[DATA];
	FILE *f = fopen(path, "wb");

	if (!f) {
		perror(path);
		exit(2);
	}
	put(f, "GGUF", 4);
	put32(f, 3);
	put64(f, 1);		/* tensors */
	put64(f, 0);		/* keys */
	put64(f, 1);
	put(f, "w", 1);
	put32(f, t->n_dims);
	for (uint32_t d = 0; d < t->n_dims; d++)
		put64(f, t->ne[d]);
	put32(f, t->type);
	put64(f, t->offset);
	put(f, zero, (size_t)(-ftell(f) & 31));
	put(f, zero, DATA);
	if (fclose(f)) {
		perror(path);
		exit(2);
	}
}

int main(void)
{
	char path[] = "/tmp/gguf_bounds.XXXXXX";
	int fd = mkstemp(path), bad = 0;
	size_t i, n = sizeof(cases) / sizeof(cases[0]);

	if (fd < 0) {
		perror("mkstemp");
		return 2;
	}
	close(fd);
	for (i = 0; i < n; i++) {
		struct gguf g;
		int opened;

		write_file(path, &cases[i]);
		opened = gguf_open(&g, path) == 0;
		if (opened)
			gguf_close(&g);
		if (opened != cases[i].opens) {
			printf("FAIL %s: %s\n", cases[i].what,
			       opened ? "opened" : "refused");
			bad++;
		}
	}
	unlink(path);
	printf("gguf_bounds: %zu files, %d wrong\n", n, bad);
	return bad != 0;
}

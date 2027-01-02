// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * The vision tower's CPU matmul (rows_mul in src/vision.c): the batched path
 * over the pool against the loop it replaces, CHARSIU_VISION_BATCH=0, on
 * random f32, f16 and Q8_0 matrices of the tower's shapes.
 *
 *   f32, f16   the same bits.
 *   Q8_0       the bits of charsiu_act_blocks + gguf_matvec a row, and within
 *              the rounding of the activation of the old path: half a step a
 *              value, so sum over blocks of max|x| / 254 * sum|w|.
 *              With CHARSIU_NO_QACT=1, the old path's bits.
 *
 * It includes the source because rows_mul is static. The Makefile runs it with
 * one thread and four, without SDOT, without repacking and without blocks.
 */
#include "../src/vision.c"

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static int bad;

static uint32_t rnd(void)
{
	rng ^= rng << 13;
	rng ^= rng >> 7;
	rng ^= rng << 17;
	return (uint32_t)(rng >> 16);
}

static float rndf(void)
{
	return (float)(int32_t)(rnd() << 1) / 2147483648.0f;
}

/* a k x n weight; a 4D one is the patch embedding's shape, flattened by rows_mul */
static void weight(struct gguf_tensor *t, uint32_t type, unsigned k, unsigned n, int conv)
{
	size_t vals = (size_t)k * n, i;
	uint8_t *d;

	memset(t, 0, sizeof(*t));
	t->type = type;
	t->n_dims = 2;
	t->ne[0] = k;
	t->ne[1] = n;
	t->ne[2] = t->ne[3] = 1;
	if (conv) {
		t->n_dims = 4;
		t->ne[0] = t->ne[1] = 16;
		t->ne[2] = k / 256;
		t->ne[3] = n;
	}
	t->nbytes = type == GGML_F32 ? vals * 4 : type == GGML_F16 ? vals * 2 : vals / 32 * 34;
	t->data = d = malloc(t->nbytes);
	if (!d)
		exit(2);
	for (i = 0; i < t->nbytes; i++)
		d[i] = (uint8_t)rnd();
	if (type == GGML_F32)
		for (i = 0; i < vals; i++)
			((float *)d)[i] = rndf() * 0.1f;
	else if (type == GGML_F16)
		for (i = 0; i < vals; i++)      /* 2^-9 .. 2^-2, either sign */
			((uint16_t *)d)[i] = (uint16_t)((rnd() & 0x8000) |
				(6 + rnd() % 8) << 10 | (rnd() & 0x3ff));
	else
		for (i = 0; i < vals / 32; i++) {
			uint16_t h = (uint16_t)((2 + rnd() % 6) << 10 | (rnd() & 0x3ff));

			memcpy(d + i * 34, &h, 2);
		}
}

static void one(uint32_t type, unsigned k, unsigned n, unsigned m, int conv)
{
	const char *flt = getenv("CHARSIU_NO_QACT"), *rep = getenv("CHARSIU_CPU_REPACK");
	int quant = type == GGML_Q8_0 && !(flt && *flt != '0');
	size_t cells = (size_t)m * n, i;
	float *x = malloc((size_t)m * k * 4), *bias = malloc(n * 4u), *w = malloc(k * 4u);
	float *old = malloc(cells * 4), *new = malloc(cells * 4), *ref = malloc(cells * 4);
	struct gguf_tensor t, f;
	struct charsiu_act a;
	double t0, t1, t2, worst = 0.0, e2 = 0.0, s2 = 0.0;
	int ok = 1, same;
	unsigned r, j, c;

	if (!x || !bias || !w || !old || !new || !ref || charsiu_act_alloc(&a, (int)k))
		exit(2);
	weight(&t, type, k, n, conv);
	f = flat2d(&t);
	for (i = 0; i < (size_t)m * k; i++)
		x[i] = rndf() * (i / 32 % 7 ? 1.0f : 9.0f);
	for (i = 0; i < n; i++)
		bias[i] = rndf();
	memset(new, 0xff, cells * 4);

	setenv("CHARSIU_VISION_BATCH", "0", 1);
	t0 = vnow();
	rows_mul(&t, bias, x, m, k, old, n, &a);
	t1 = vnow();
	unsetenv("CHARSIU_VISION_BATCH");
	rows_mul(&t, bias, x, m, k, new, n, &a);
	t2 = vnow();
	same = !memcmp(old, new, cells * 4);

	if (!quant) {
		ok = same;
	} else {
		for (j = 0; j < m; j++) {
			charsiu_act_set(&a, x + (size_t)j * k, (int)k);
			charsiu_act_blocks(&a);
			gguf_matvec(&f, &a, ref + (size_t)j * n, 0, n);
			for (r = 0; r < n; r++)
				ref[(size_t)j * n + r] += bias[r];
		}
		ok = !memcmp(ref, new, cells * 4);
		/* the int8 path ran at all, and repacked where it should have */
		ok &= !same;
		if (m >= 24 && !(rep && *rep == '0'))
			ok &= cpukern_have(&f) != NULL;
		/* every output of 16 rows against its own bound */
		for (r = 0; r < n; r += n / 16) {
			gguf_row_f32(&f, r, w);
			for (j = 0; j < m; j++) {
				const float *xj = x + (size_t)j * k;
				double lim = 1e-6, mag = 0.0, d;

				for (c = 0; c < k; c += 32) {
					double mx = 0.0, sw = 0.0;

					for (i = c; i < c + 32; i++) {
						mx = fmax(mx, fabs(xj[i]));
						sw += fabs(w[i]);
						mag += fabs((double)w[i] * xj[i]);
					}
					lim += mx / 254.0 * sw;
				}
				lim += mag * k * 1.2e-7;        /* the float sums' own */
				d = fabs((double)new[(size_t)j * n + r] -
					 old[(size_t)j * n + r]);
				worst = fmax(worst, d / lim);
			}
		}
		ok &= worst <= 1.0;
	}
	for (i = 0; i < cells; i++) {
		e2 += ((double)new[i] - old[i]) * ((double)new[i] - old[i]);
		s2 += (double)old[i] * old[i];
	}
	printf("  %s %-4s %5u x %-4u %4u rows%s: %s the old path", ok ? "ok  " : "FAIL",
	       type == GGML_F32 ? "f32" : type == GGML_F16 ? "f16" : "q8_0", k, n, m,
	       conv ? " (4D)" : "", same ? "the bits of" : "not the bits of");
	if (!same)
		printf(", rms %.2f%%, worst %.2f of the bound", 100.0 * sqrt(e2 / s2), worst);
	printf("; %.1f -> %.1f ms\n", t1 - t0, t2 - t1);
	bad += !ok;
	cpukern_forget(t.data, t.nbytes);
	charsiu_act_free(&a);
	free((void *)t.data);
	free(x); free(bias); free(w); free(old); free(new); free(ref);
}

int main(void)
{
	static const uint32_t ty[] = { GGML_F32, GGML_F16, GGML_Q8_0 };

	charsiu_threads_start(0);
	printf("vision_rows, %d threads\n", charsiu_threads());
	for (unsigned i = 0; i < 3; i++) {
		one(ty[i], 768, 768, 2, 0);
		one(ty[i], 768, 770, 23, 0);    /* too few rows to repack for */
		one(ty[i], 768, 771, 130, 0);   /* rows past a group of four, a short block */
		one(ty[i], 3072, 768, 65, 0);
		one(ty[i], 12288, 576, 64, 0);  /* the projector, the widest */
		one(ty[i], 768, 768, 70, 1);    /* the patch embedding */
	}
	one(GGML_Q8_0, 768, 768, 1024, 0);
	printf("vision_rows: %s\n", bad ? "FAILED" : "pass");
	return bad != 0;
}

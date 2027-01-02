// SPDX-License-Identifier: GPL-2.0
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */
/*
 * A picture off the disk, in the shape a vision tower reads.
 *
 * THE PREPROCESSING IS PART OF THE MODEL. A tower trained on one resize and
 * one normalisation, fed another, does not fail: it answers confidently about
 * a different picture. So the mean and the standard deviation come from the
 * mmproj's own keys, and the resize is written down here rather than left to
 * whatever the caller had lying around.
 */
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_NO_STDIO_WRITE

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * WHAT ONE DECODE MAY HOLD. The size in the header does not say it: 16 bits a
 * channel costs four times 8, and a 20 x 20 png may inflate to gigabytes. So
 * the decoder's own allocations are counted, and the one that goes over fails.
 */
static _Thread_local size_t room = SIZE_MAX;
static _Thread_local int room_out;
#define ROOM_HEAD 16                    /* the block's size, kept aligned */

static void *room_resize(void *p, size_t n)
{
	size_t old = p ? *(size_t *)((char *)p - ROOM_HEAD) : 0;
	char *q;

	if (n > SIZE_MAX - ROOM_HEAD || (n > old && n - old > room)) {
		room_out = 1;
		return NULL;
	}
	q = realloc(p ? (char *)p - ROOM_HEAD : NULL, n + ROOM_HEAD);
	if (!q)
		return NULL;
	room = room + old - n;
	*(size_t *)q = n;
	return q + ROOM_HEAD;
}

static void room_free(void *p)
{
	if (!p)
		return;
	p = (char *)p - ROOM_HEAD;
	room += *(size_t *)p;
	free(p);
}

#define STBI_MALLOC(n) room_resize(NULL, n)
#define STBI_REALLOC(p, n) room_resize(p, n)
#define STBI_FREE(p) room_free(p)
#include "stb_image.h"

#include "charsiu_llm.h"
#include "charsiu_vision.h"

/*
 * Bilinear, on the half pixel centres.
 *
 * HALF PIXEL CENTRES, not corner aligned. torchvision's default and PIL's
 * both map dst pixel i to src (i + 0.5) * scale - 0.5, and the corner aligned
 * form ((i * (w - 1)) / (dw - 1)) differs by half a pixel at every point. On a
 * 512 wide image that is a shift no test of ours would notice and every caption
 * would be slightly about the wrong crop.
 */
static void resize_bilinear(const unsigned char *src, int sw, int sh, int comp,
			    float *dst, int dw, int dh)
{
	int c, y, x;

	for (c = 0; c < 3; c++) {
		int sc = c < comp ? c : comp - 1;

		for (y = 0; y < dh; y++) {
			float fy = ((float)y + 0.5f) * (float)sh / (float)dh - 0.5f;
			int y0 = (int)floorf(fy), y1 = y0 + 1;
			float wy = fy - (float)y0;

			if (y0 < 0) { y0 = 0; }
			if (y1 < 0) { y1 = 0; }
			if (y0 > sh - 1) { y0 = sh - 1; }
			if (y1 > sh - 1) { y1 = sh - 1; }

			for (x = 0; x < dw; x++) {
				float fx = ((float)x + 0.5f) * (float)sw /
					   (float)dw - 0.5f;
				int x0 = (int)floorf(fx), x1 = x0 + 1;
				float wx = fx - (float)x0, a, b;

				if (x0 < 0) { x0 = 0; }
				if (x1 < 0) { x1 = 0; }
				if (x0 > sw - 1) { x0 = sw - 1; }
				if (x1 > sw - 1) { x1 = sw - 1; }

				a = (1.0f - wx) *
				    (float)src[((size_t)y0 * sw + x0) * comp + sc] +
				    wx * (float)src[((size_t)y0 * sw + x1) * comp + sc];
				b = (1.0f - wx) *
				    (float)src[((size_t)y1 * sw + x0) * comp + sc] +
				    wx * (float)src[((size_t)y1 * sw + x1) * comp + sc];
				dst[((size_t)c * dh + y) * dw + x] =
					((1.0f - wy) * a + wy * b) / 255.0f;
			}
		}
	}
}

/*
 * Load `path`, resize it to `side` x `side`, scale to 0..1 and lay it out as
 * [3][side][side]. The caller normalises with the tower's own mean and std.
 *
 * IT SQUASHES RATHER THAN CROPS. Every tower here takes a square, and the
 * two ways to get one are to letterbox and to stretch. Stretching is what
 * transformers' image processors do for these models, so it is what this does;
 * it is written here so that when a caption is subtly wrong about a very tall
 * photograph, this is a line to read rather than a thing to guess.
 */
static float *to_square(unsigned char *px, int w, int h, const char *name,
			unsigned side, char *err, size_t errlen)
{
	float *out;

	if (!px) {
		snprintf(err, errlen, "%s: %s", name, stbi_failure_reason());
		return NULL;
	}
	out = malloc((size_t)3 * side * side * sizeof(float));
	if (!out) {
		stbi_image_free(px);
		snprintf(err, errlen, "%u x %u will not allocate", side, side);
		return NULL;
	}
	resize_bilinear(px, w, h, 3, out, (int)side, (int)side);
	stbi_image_free(px);
	return out;
}

/* three channels asked for: a gray png with alpha has two, and its second one
 * is not green */
float *charsiu_image_load(const char *path, unsigned side, char *err,
			  size_t errlen)
{
	int w = 0, h = 0, comp = 0;
	unsigned char *px = stbi_load(path, &w, &h, &comp, 3);

	return to_square(px, w, h, path, side, err, errlen);
}

/*
 * The scans of a jpeg, 0 for anything else. A progressive one may have any
 * number, every one goes over the whole picture, and a hundred bytes are
 * enough for one. FF DA never stands in a scan's data, so this is at least
 * their number; a stray pair in the metadata may add to it.
 */
static unsigned jpeg_scans(const unsigned char *p, size_t len)
{
	unsigned n = 0;

	if (!len || p[0] != 0xff)
		return 0;
	for (size_t i = 0; i + 1 < len; i++)
		n += p[i] == 0xff && p[i + 1] == 0xda;
	return n;
}

/*
 * The same from memory, for a picture somebody sent. The size is read before
 * the pixels are: a few kilobytes of png can ask for gigabytes. And the decode
 * holds at most a quarter of `avail` (0: not known) and CHARSIU_IMAGE_MAX_BYTES,
 * but always enough for a picture of twice the side the tower takes.
 */
float *charsiu_image_load_mem(const void *buf, size_t len, const char *name,
			      unsigned side, uint64_t avail, char *err,
			      size_t errlen)
{
	uint64_t cap = CHARSIU_IMAGE_MAX_BYTES, least = (uint64_t)side * side * 64;
	unsigned scans;
	int w = 0, h = 0, comp = 0;
	unsigned char *px;
	float *out;

	if (len > 0x7fffffff ||
	    !stbi_info_from_memory(buf, (int)len, &w, &h, &comp)) {
		snprintf(err, errlen, "%s is not a jpeg, png, bmp or gif this "
			 "can read", name);
		return NULL;
	}
	/* a bmp stored from the top down has its height negative; the most
	 * negative one has no other sign, and fails the check as it is */
	if (h < 0 && h != INT_MIN)
		h = -h;
	if ((uint64_t)w * (uint64_t)h > CHARSIU_IMAGE_MAX_PIXELS) {
		snprintf(err, errlen, "%s is %d x %d; the most is %u million "
			 "pixels", name, w, h, CHARSIU_IMAGE_MAX_PIXELS / 1000000u);
		return NULL;
	}
	scans = jpeg_scans(buf, len);
	if (scans > CHARSIU_IMAGE_MAX_SCANS ||
	    (uint64_t)w * (uint64_t)h * scans > CHARSIU_IMAGE_MAX_WORK) {
		snprintf(err, errlen, "%s is a jpeg of %d x %d in %u scans, too "
			 "much to decode; save it again as a baseline jpeg",
			 name, w, h, scans);
		return NULL;
	}
	if (avail && avail / 4 < cap)
		cap = avail / 4;
	if (cap < least)
		cap = least;
	room = (size_t)cap;
	room_out = 0;
	px = stbi_load_from_memory(buf, (int)len, &w, &h, &comp, 3);
	out = to_square(px, w, h, name, side, err, errlen);
	if (!px && room_out)
		snprintf(err, errlen, "%s (%d x %d) takes more than %u MB of "
			 "memory to decode; send a smaller one", name, w, h,
			 (unsigned)(cap >> 20));
	room = SIZE_MAX;
	return out;
}

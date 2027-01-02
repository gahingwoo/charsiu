/*
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 * SPDX-License-Identifier: GPL-2.0
 *
 * charsiu serve: an OpenAI compatible endpoint, so that every chat front end
 * that already exists works against this board.
 *
 * WHY THIS AND NOT A GUI OF OUR OWN. The audience for this board is not only
 * people who live in a terminal. The shortest path to "open a browser and talk
 * to it" is to speak a protocol the browsers' front ends already speak, which
 * is what ollama did and why it had a graphical story long before it had a GUI.
 * The endpoints and the request fields it reads are listed in usage() below,
 * which is what --help prints.
 *
 * ONE REQUEST AT A TIME, ON PURPOSE. The NPU is a single serial resource:
 * two decodes do not overlap, they queue, and a threaded server would only move
 * the queue somewhere less visible. Requests are served in order.
 *
 * AND THE MODEL STAYS STAGED. Building the NPU tensors takes about twenty
 * seconds, which is the whole reason a server is worth having: it is paid once
 * at startup and never again.
 *
 * WHAT A REQUEST COSTS. The OpenAI API is stateless, so every request carries
 * the whole conversation. Only the part the KV cache does not already hold is
 * read, and it is read in batches, as charsiu_run reads a prompt (src/prompt.c).
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <ctype.h>
#include <errno.h>
#include <time.h>
#include <signal.h>
#include <stdarg.h>
#include <arpa/inet.h>
#include <sys/time.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include "charsiu_llm.h"
#include "charsiu_npu3588.h"
#include "charsiu_vision.h"
#include "../src/peergone.h"

static struct llama_model M;
static struct llama_state *ST;
static const char *MODEL_NAME = "charsiu";
static int N_CTX = 2048;
/* no -c: the memory budget may lower the default (llama_state_new) */
static int CTX_AUTO = 1;
static float TEMP = 0.0f, TOP_P = 0.9f;
static enum chat_fmt CHAT = CHAT_LLAMA3;   /* set from the vocabulary at load */

/*
 * WHAT THE KV CACHE ACTUALLY HOLDS, prompt and reply both, so the next
 * request can keep the part that has not changed.
 *
 * The API is stateless and the client resends the whole history every turn, so
 * the previous version threw the cache away and re-ran all of it: turn ten
 * re-prefilled the nine turns before it. That is O(n^2) on exactly the workload
 * where prefill hurts, so it is made to happen once instead.
 *
 * THIS DOES NOT SPECULATE. charsiu_run does on the RK3588, so decode there is
 * slower than the same thing through `charsiu`.
 */
static int32_t *CACHED;
static int CACHED_N, CACHED_MAX;

/*
 * The buffers a request is built in, sized from the context at startup. They
 * were fixed (64 KB of prompt, 32 KB a message, 8192 token ids), so a -c past
 * 8192 could never be filled, and a long conversation was cut at whatever byte
 * the buffer ended on -- or ran past it: chat_turn returns what it WOULD have
 * written, and adding that to the offset walked off the end of the prompt.
 */
static char *PROMPT, *CONTENT;
static size_t PROMPT_MAX;
static int32_t *IDS;
static int IDS_MAX;

/* forward one token and remember that the cache now holds it */
static const float *feed(int32_t tok)
{
	const float *l = llama_forward(ST, tok, ST->pos);

	if (CACHED_N < CACHED_MAX)
		CACHED[CACHED_N++] = tok;
	return l;
}
static uint64_t SEED = 1234;

/*
 * THE NPU'S HOLD ON THE CPUs, for the model and the tower together: dropped
 * between requests, back before the first token (see main).
 */
static struct charsiu_vision VIS;
static int SEES;                       /* VIS is open and fits this model */
static void npu_idle(int idle)
{
	if (SEES)
		charsiu_npu_idle(VIS.pool.dev, idle);
	if (ST) {
		charsiu_npu_idle(ST->pool.dev, idle);
		npu3588_idle(ST->r88, idle);
	}
}

static struct llama_state *new_state(void)
{
	struct llama_state *s = llama_state_new(&M, CTX_AUTO ? -N_CTX : N_CTX);

	/* one state for every conversation: each prompt picks its attention */
	if (s)
		s->mirror_again = 1;
	return s;
}

/* ---- just enough JSON ---------------------------------------------------- */

/* Find "key" at the top level of an object and return the byte after its colon. */
static const char *j_find(const char *s, const char *end, const char *key)
{
	size_t kl = strlen(key);
	int depth = 0, instr = 0;

	for (const char *p = s; p < end; p++) {
		if (instr) {
			if (*p == '\\') { p++; continue; }
			if (*p == '"') instr = 0;
			continue;
		}
		if (*p == '"') {
			/* only a key at OUR depth counts: a "content" inside a
			 * nested message object must not answer for the request's
			 * own fields. */
			/*
			 * AND ONLY A KEY: the string has to be followed by a
			 * colon. Anthropic's text block is {"type":"text",
			 * "text":"..."}, and the VALUE "text" matched first, so
			 * every such turn read as empty and the model answered
			 * the system prompt alone.
			 */
			if (depth == 1 && (size_t)(end - p) > kl + 1 &&
			    !strncmp(p + 1, key, kl) && p[kl + 1] == '"') {
				const char *q = p + kl + 2;

				while (q < end && (*q == ' ' || *q == '\t' ||
						   *q == '\n' || *q == '\r'))
					q++;
				if (q < end && *q == ':') {
					for (q++; q < end && (*q == ' ' || *q == '\t' ||
							      *q == '\n' || *q == '\r'); q++)
						;
					return q;
				}
			}
			instr = 1;
			continue;
		}
		if (*p == '{' || *p == '[') depth++;
		else if (*p == '}' || *p == ']') depth--;
	}
	return NULL;
}

static unsigned j_hex4(const char *p, const char *end)
{
	unsigned cp = 0;

	for (int i = 0; i < 4; i++) {
		char c = p + i < end ? p[i] : '0';

		cp = cp * 16 + (unsigned)(c >= '0' && c <= '9' ? c - '0' :
				(c | 32) >= 'a' && (c | 32) <= 'f' ? (c | 32) - 'a' + 10 : 0);
	}
	return cp;
}

/*
 * Copy a JSON string value into dst, resolving escapes. Returns bytes written.
 * J_TRUNC is set if the value did not fit, so the caller can refuse the
 * request instead of answering a question that was cut off half way.
 */
static int J_TRUNC;
#define PIC_MARK ((char)0xff)
static size_t j_str(const char *p, const char *end, char *dst, size_t max)
{
	size_t n = 0;

	if (p >= end || *p != '"') return 0;
	p++;
	while (p < end && *p != '"' && n + 4 < max) {
		if (*p == '\\' && p + 1 < end) {
			p++;
			switch (*p) {
			case 'n': dst[n++] = '\n'; break;
			case 't': dst[n++] = '\t'; break;
			case 'r': dst[n++] = '\r'; break;
			case 'b': dst[n++] = '\b'; break;
			case 'f': dst[n++] = '\f'; break;
			case 'u': {
				/* \uXXXX has to become utf-8 or the prompt is
				 * mangled for every language that needs it. */
				unsigned cp = j_hex4(p + 1, end);

				p += 4;
				/*
				 * A CHARACTER PAST U+FFFF IS TWO ESCAPES, a
				 * surrogate pair, and Python's json.dumps writes
				 * every emoji that way by default. Encoding each
				 * half on its own made six bytes that are not
				 * utf-8 at all.
				 */
				if (cp >= 0xd800 && cp < 0xdc00 && p + 6 < end &&
				    p[1] == '\\' && p[2] == 'u') {
					unsigned lo = j_hex4(p + 3, end);

					if (lo >= 0xdc00 && lo < 0xe000) {
						cp = 0x10000 + ((cp - 0xd800) << 10) +
						     (lo - 0xdc00);
						p += 6;
					}
				}
				/* nor does a NUL end the text: this is a C string */
				if (!cp || (cp >= 0xd800 && cp < 0xe000)) cp = 0xfffd;
				if (cp < 0x80) dst[n++] = (char)cp;
				else if (cp < 0x800) {
					dst[n++] = (char)(0xc0 | (cp >> 6));
					dst[n++] = (char)(0x80 | (cp & 0x3f));
				} else if (cp < 0x10000) {
					dst[n++] = (char)(0xe0 | (cp >> 12));
					dst[n++] = (char)(0x80 | ((cp >> 6) & 0x3f));
					dst[n++] = (char)(0x80 | (cp & 0x3f));
				} else {
					dst[n++] = (char)(0xf0 | (cp >> 18));
					dst[n++] = (char)(0x80 | ((cp >> 12) & 0x3f));
					dst[n++] = (char)(0x80 | ((cp >> 6) & 0x3f));
					dst[n++] = (char)(0x80 | (cp & 0x3f));
				}
				break;
			}
			default: dst[n++] = *p; break;
			}
			p++;
			continue;
		}
		dst[n++] = *p++;
	}
	if (p < end && *p != '"')
		J_TRUNC = 1;
	/* PIC_MARK stands for a picture in the prompt, and only this server
	 * writes it; the byte is in no utf-8 text */
	for (size_t i = 0; i < n; i++)
		if (dst[i] == PIC_MARK) dst[i] = '?';
	dst[n] = 0;
	return n;
}

/* ---- pictures ------------------------------------------------------------ */

static const char *jv_str(const char *p, const char *e);
static const char *jv_val(const char *p, const char *e, int depth);

#define N_PIC 8                         /* the most one request may carry */

/* the pictures of the request being read: base64, still in its body */
static struct { const char *p, *end; } REQ_PIC[N_PIC];
static int REQ_N;
static char PIC_ERR[640];               /* why this request's cannot be used */
static char NO_SIGHT[512];              /* why no picture can, when !SEES */
static unsigned IMG_TOK;                /* the tokens each one is */

/* does the string value at p say `want`? */
static int j_is(const char *p, const char *want)
{
	size_t n = strlen(want);

	return p && *p == '"' && !strncmp(p + 1, want, n) && p[n + 1] == '"';
}

/* the value of `key` in the object at p, or NULL */
static const char *j_in(const char *p, const char *end, const char *key)
{
	const char *stop = p && *p == '{' ? jv_val(p, end, 0) : NULL;

	return stop ? j_find(p, stop, key) : NULL;
}

/*
 * Is this content block a picture? 0 no, 1 yes and its base64 is REQ_PIC's
 * next, -1 yes and PIC_ERR says why it cannot be used.
 *
 *   OpenAI     {"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}
 *   Anthropic  {"type":"image","source":{"type":"base64","data":"..."}}
 *
 * A PICTURE IS NEVER SKIPPED. It was, and the model then answered a question
 * about a picture it had not been given, with nothing to tell the client so.
 *
 * AND NEVER FETCHED. An http address would have this board ask for any page
 * its own network can reach, on behalf of whoever can reach the board.
 */
static int pic_block(const char *obj, const char *end)
{
	const char *type = j_find(obj, end, "type");
	const char *v = j_find(obj, end, "image_url"), *q;

	/* a client that writes its unset fields too: not a picture */
	if (v && *v == 'n')
		v = NULL;
	if (!v && !j_is(type, "image") && !j_is(type, "image_url") &&
	    !j_is(type, "input_image"))
		return 0;
	if (PIC_ERR[0])
		return -1;              /* the first reason is the one given */
	if (!SEES) {
		snprintf(PIC_ERR, sizeof(PIC_ERR), "%s", NO_SIGHT);
		return -1;
	}
	if (REQ_N == N_PIC) {
		snprintf(PIC_ERR, sizeof(PIC_ERR), "at most %d pictures in a "
			 "conversation", N_PIC);
		return -1;
	}
	if (v) {
		if (*v == '{')
			v = j_in(v, end, "url");
		if (!v || *v != '"')
			goto shape;
		q = v + 1;
		v = NULL;
		if (!strncasecmp(q, "data:", 5)) {
			const char *stop = jv_str(q - 1, end);
			const char *c = stop ? memchr(q, ',', (size_t)(stop - q)) : NULL;

			if (c && c - q >= 7 && !strncasecmp(c - 7, ";base64", 7))
				v = c + 1;
		}
	} else {
		v = j_find(obj, end, "source");
		if (v && *v == '{' && !j_is(j_in(v, end, "type"), "base64"))
			v = NULL;
		else
			v = j_in(v, end, "data");
		if (v)
			v = *v == '"' ? v + 1 : NULL;
	}
	if (!v)
		goto shape;
	REQ_PIC[REQ_N].p = v;
	REQ_PIC[REQ_N].end = jv_str(v - 1, end) - 1;
	REQ_N++;
	return 1;
shape:
	snprintf(PIC_ERR, sizeof(PIC_ERR), "a picture has to come in the "
		 "request itself, as base64 (OpenAI: image_url with a "
		 "data:image/...;base64, URL; Anthropic: a base64 source); "
		 "this server does not download one");
	return -1;
}

/*
 * base64 out of a JSON string: / may be spelled \/ and + may be \u002b (.NET
 * does), and line breaks are allowed. The length, or 0 if it is not base64.
 */
static size_t b64(const char *p, const char *end, unsigned char *dst)
{
	size_t n = 0;
	unsigned acc = 0, bits = 0, pad = 0, digits = 0;

	while (p < end) {
		unsigned c = (unsigned char)*p++, d;

		if (c == '\\' && p < end) {
			c = (unsigned char)*p++;
			if (c == 'n' || c == 'r' || c == 't')
				continue;
			if (c == 'u') {
				c = j_hex4(p, end);
				p += 4;
			}
		}
		if (c == ' ')
			continue;
		if (c == '=') {
			pad++;
			continue;
		}
		if (c >= 'A' && c <= 'Z') d = c - 'A';
		else if (c >= 'a' && c <= 'z') d = c - 'a' + 26;
		else if (c >= '0' && c <= '9') d = c - '0' + 52;
		else if (c == '+' || c == '-') d = 62;
		else if (c == '/' || c == '_') d = 63;
		else return 0;
		if (pad)
			return 0;
		digits++;
		acc = acc << 6 | d;
		bits += 6;
		if (bits >= 8) {
			bits -= 8;
			dst[n++] = (unsigned char)(acc >> bits);
		}
	}
	return digits % 4 == 1 || pad > 2 ? 0 : n;
}

/*
 * WHAT THE TOWER MADE OF A PICTURE, KEPT. The client sends the whole
 * conversation every turn, its pictures too, and the tower takes seconds. Each
 * has a number of its own, never used again, and minus that number stands for
 * its tokens in IDS and CACHED: so the KV cache keeps a picture as it keeps
 * text, and another picture in the same place never matches.
 */
static struct pic {
	uint64_t h1, h2;
	size_t len;
	int32_t id;                     /* negative; 0 is an empty slot */
	unsigned long used;
	float *e;                       /* IMG_TOK rows of n_embd */
} PICS[N_PIC];

static const float *pic_rows(int32_t id)
{
	for (int i = 0; i < N_PIC; i++)
		if (PICS[i].id == id)
			return PICS[i].e;
	return NULL;
}

/*
 * The pictures of this request through the tower, those it has not seen.
 * ids[k] is what stands for picture k. 0, or -1 with PIC_ERR (a bad picture),
 * -2 the client is gone, -3 with PIC_ERR (this end's fault).
 */
static int pics_encode(int32_t *ids, int (*gone)(void *), void *arg)
{
	static unsigned long tick;
	static int32_t last;
	unsigned long first = tick + 1;

	for (int k = 0; k < REQ_N; k++) {
		const char *p = REQ_PIC[k].p, *end = REQ_PIC[k].end;
		unsigned char *raw = malloc((size_t)(end - p) / 4 * 3 + 4);
		struct pic *s = NULL;
		uint64_t h1 = 0xcbf29ce484222325u, h2 = 0x9e3779b97f4a7c15u;
		size_t len;
		char name[32];
		float *px;
		int rc;

		snprintf(name, sizeof(name), "picture %d", k + 1);
		if (!raw)
			goto no_mem;
		len = b64(p, end, raw);
		if (!len) {
			snprintf(PIC_ERR, sizeof(PIC_ERR), "%s is not base64", name);
			free(raw);
			return -1;
		}
		for (size_t i = 0; i < len; i++) {
			h1 = (h1 ^ raw[i]) * 0x100000001b3u;
			h2 = (h2 + raw[i]) * 0xff51afd7ed558ccdu;
			h2 ^= h2 >> 32;
		}
		for (int i = 0; i < N_PIC; i++)
			if (PICS[i].id && PICS[i].h1 == h1 &&
			    PICS[i].h2 == h2 && PICS[i].len == len)
				s = &PICS[i];
		if (s) {
			free(raw);
			s->used = ++tick;
			ids[k] = s->id;
			continue;
		}
		if (gone(arg)) {
			free(raw);
			return -2;
		}
		/* the oldest: there are as many slots as a request may fill, so
		 * never one of this request's */
		s = &PICS[0];
		for (int i = 1; i < N_PIC; i++)
			if (PICS[i].used < s->used)
				s = &PICS[i];
		if (s->used >= first) {
			free(raw);
			goto no_mem;    /* cannot happen */
		}
		px = charsiu_image_load_mem(raw, len, name, VIS.image_size,
					    charsiu_mem_available(), PIC_ERR, sizeof(PIC_ERR));
		free(raw);
		if (!px)
			return -1;
		if (!s->e)
			s->e = malloc((size_t)IMG_TOK * M.n_embd * sizeof(float));
		s->id = 0;
		if (!s->e) {
			free(px);
			goto no_mem;
		}
		charsiu_vision_normalise(&VIS, px);
		rc = charsiu_vision_encode(&VIS, px, s->e);
		free(px);
		if (rc) {
			snprintf(PIC_ERR, sizeof(PIC_ERR), "the vision tower "
				 "would not run on %s", name);
			return -3;
		}
		s->h1 = h1;
		s->h2 = h2;
		s->len = len;
		s->used = ++tick;
		ids[k] = s->id = --last;
	}
	return 0;
no_mem:
	snprintf(PIC_ERR, sizeof(PIC_ERR), "no memory for the pictures");
	return -3;
}

/*
 * Copy a message's content.
 *
 * OPENAI SENDS A STRING, ANTHROPIC SENDS EITHER. Its content is often an
 * array of typed blocks, and reading that with j_str() returns nothing at all,
 * so the turn arrives empty and the model answers a question nobody asked.
 * Take the text out of every text block, a PIC_MARK for every picture (on a
 * line of its own, as charsiu_run puts it), and ignore the rest: a tool_result
 * is not something this can run.
 */
static size_t j_content(const char *p, const char *end, char *dst, size_t max)
{
	int depth = 0, instr = 0, was_pic = 0;
	const char *obj = NULL;
	size_t n = 0;

	if (p >= end) return 0;
	if (*p == '"') return j_str(p, end, dst, max);
	if (*p != '[') return 0;

	for (p++; p < end; p++) {
		if (instr) {
			if (*p == '\\') { p++; continue; }
			if (*p == '"') instr = 0;
			continue;
		}
		if (*p == '"') { instr = 1; continue; }
		if (*p == '{') { if (depth++ == 0) obj = p; continue; }
		if (*p == '}') {
			if (--depth == 0 && obj) {
				const char *t = j_find(obj, p + 1, "text");
				int pic = pic_block(obj, p + 1);

				if (n + 8 >= max) {
					if (pic || (t && *t == '"')) J_TRUNC = 1;
				} else if (pic) {
					if (n && dst[n - 1] != '\n')
						dst[n++] = '\n';
					if (pic > 0)
						dst[n++] = PIC_MARK;
					was_pic = 1;
				} else if (t && *t == '"' && t[1] != '"') {
					if (was_pic)
						dst[n++] = '\n';
					was_pic = 0;
					n += j_str(t, p + 1, dst + n, max - n);
				}
			}
			continue;
		}
		if (*p == ']' && depth == 0) break;
	}
	dst[n] = 0;
	return n;
}

static double now_s(void)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/*
 * WRITES TO THE CONNECTION GO THROUGH send(), NOT THE CRT. On Windows the
 * connection is a Winsock socket behind a CRT descriptor (woa-rockchip-npu
 * port/compat), and the UCRT's stdio on it is not reliable for writing:
 * fprintf sent nothing and set the error flag (every reply lost its status
 * line and body, clients saw HTTP/0.9, the server thought the client had
 * gone), and with that worked around, single bytes still went missing (the
 * LF of a CR LF, so no client found the end of the headers).
 *
 * So everything written to the connection collects in CONN (not OUT: the
 * Windows headers define OUT away) and goes out
 * with send() at each fflush (the stream calls one after every event) and
 * at fclose; the stream functions below are routed here for the connection
 * and left alone for stdout and stderr. One connection is served at a time.
 */
static struct {
	char buf[16384];
	size_t n;
	int err;                /* a send failed: the client is gone */
	double waited;          /* seconds in send(), over the whole reply */
} CONN;

static int out_is_std(FILE *f) { return f == stdout || f == stderr; }

static int out_flush(FILE *f)
{
	size_t done = 0;
#ifdef MSG_NOSIGNAL
	const int flags = MSG_NOSIGNAL;
#else
	const int flags = 0;
#endif

	if (out_is_std(f)) return (fflush)(f);
	while (done < CONN.n && !CONN.err) {
		double t = now_s();
		long long w = (long long)send(fileno(f), CONN.buf + done, CONN.n - done, flags);

		CONN.waited += now_s() - t;
		if (w <= 0 || CONN.waited > 60) CONN.err = 1;
		else done += (size_t)w;
	}
	CONN.n = 0;
	return CONN.err ? EOF : 0;
}

static size_t out_write(const void *p, size_t size, size_t count, FILE *f)
{
	const char *c = p;
	size_t left = size * count;

	if (out_is_std(f)) return (fwrite)(p, size, count, f);
	while (left) {
		size_t k = sizeof(CONN.buf) - CONN.n;
		if (k > left) k = left;
		memcpy(CONN.buf + CONN.n, c, k);
		CONN.n += k;
		c += k;
		left -= k;
		if (CONN.n == sizeof(CONN.buf) && out_flush(f)) return 0;
	}
	return CONN.err ? 0 : count;
}

static int out_puts(const char *s, FILE *f)
{
	size_t n = strlen(s);

	if (out_is_std(f)) return (fputs)(s, f);
	return (!n || out_write(s, 1, n, f) == n) ? 0 : EOF;
}

static int out_putc(int ch, FILE *f)
{
	unsigned char b = (unsigned char)ch;

	if (out_is_std(f)) return (fputc)(ch, f);
	return out_write(&b, 1, 1, f) == 1 ? ch : EOF;
}

static int out_error(FILE *f)
{
	return out_is_std(f) ? (ferror)(f) : CONN.err;
}

static int out_close(FILE *f)
{
	if (!out_is_std(f)) out_flush(f);
	return (fclose)(f);
}

static int out_printf(FILE *f, const char *fmt, ...)
	__attribute__((format(printf, 2, 3)));
static int out_printf(FILE *f, const char *fmt, ...)
{
	char tmp[1024], *p = tmp;
	va_list ap;
	int n;

	va_start(ap, fmt);
	n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
	va_end(ap);
	if (n < 0) return n;
	if ((size_t)n >= sizeof(tmp)) {
		p = malloc((size_t)n + 1);
		if (!p) return -1;
		va_start(ap, fmt);
		vsnprintf(p, (size_t)n + 1, fmt, ap);
		va_end(ap);
	}
	if (out_write(p, 1, (size_t)n, f) != (size_t)n) n = -1;
	if (p != tmp) free(p);
	return n;
}

#define fputs(s, f)             out_puts((s), (f))
#define fputc(c, f)             out_putc((c), (f))
#define fwrite(p, s, n, f)      out_write((p), (s), (n), (f))
#define fflush(f)               out_flush(f)
#define ferror(f)               out_error(f)
#define fclose(f)               out_close(f)

/* the length of the character s[0..n) begins with, 0 if that is not utf-8 */
static size_t utf8_len(const char *s, size_t n)
{
	const unsigned char *u = (const unsigned char *)s;
	size_t l = u[0] < 0x80 ? 1 : u[0] >= 0xc2 && u[0] < 0xe0 ? 2 :
		   (u[0] & 0xf0) == 0xe0 ? 3 : u[0] >= 0xf0 && u[0] < 0xf5 ? 4 : 0;

	if (!l || l > n) return 0;
	for (size_t i = 1; i < l; i++)
		if ((u[i] & 0xc0) != 0x80) return 0;
	/* too long a spelling, a surrogate, past U+10FFFF */
	if ((u[0] == 0xe0 && u[1] < 0xa0) || (u[0] == 0xed && u[1] >= 0xa0) ||
	    (u[0] == 0xf0 && u[1] < 0x90) || (u[0] == 0xf4 && u[1] >= 0x90))
		return 0;
	return l;
}

static void j_escape(FILE *f, const char *s, size_t n)
{
	for (size_t i = 0; i < n; i++) {
		unsigned char c = (unsigned char)s[i];

		if (c >= 0x80) {
			size_t l = utf8_len(s + i, n - i);

			if (l) {
				fwrite(s + i, 1, l, f);
				i += l - 1;
				continue;
			}
			/* one U+FFFD for a lead byte and what follows it */
			fputs("\xef\xbf\xbd", f);
			while (c >= 0xc0 && i + 1 < n &&
			       ((unsigned char)s[i + 1] & 0xc0) == 0x80)
				i++;
			continue;
		}

		switch (c) {
		case '"':  fputs("\\\"", f); break;
		case '\\': fputs("\\\\", f); break;
		case '\n': fputs("\\n", f); break;
		case '\r': fputs("\\r", f); break;
		case '\t': fputs("\\t", f); break;
		default:
			/* control bytes must be escaped or the JSON is invalid
			 * and the client drops the whole message */
			if (c < 0x20) out_printf(f, "\\u%04x", c);
			else fputc(c, f);
		}
	}
}


/*
 * IS THE BODY JSON AT ALL. The reader above is forgiving on purpose, and that
 * made a truncated or misquoted body come back as "no messages" or, worse, as
 * an answer to whatever half of it parsed. A client author needs to hear that
 * the body is broken, so check its shape once before reading anything out of it.
 */
static const char *jv_ws(const char *p, const char *e)
{
	while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r'))
		p++;
	return p;
}

static const char *jv_str(const char *p, const char *e)
{
	for (p++; p < e; p++) {
		if (*p == '\\') {
			if (++p < e && *p == 'u')
				for (int i = 0; i < 4; i++)
					if (++p >= e || !isxdigit((unsigned char)*p))
						return NULL;
			continue;
		}
		if (*p == '"') return p + 1;
		if ((unsigned char)*p < 0x20) return NULL;
	}
	return NULL;
}

static const char *jv_val(const char *p, const char *e, int depth)
{
	p = jv_ws(p, e);
	if (p >= e || depth > 64) return NULL;
	if (*p == '{' || *p == '[') {
		int obj = *p == '{';
		char close = obj ? '}' : ']';

		p = jv_ws(p + 1, e);
		if (p < e && *p == close) return p + 1;
		for (;;) {
			if (obj) {
				p = jv_ws(p, e);
				if (p >= e || *p != '"' || !(p = jv_str(p, e)))
					return NULL;
				p = jv_ws(p, e);
				if (p >= e || *p != ':') return NULL;
				p++;
			}
			if (!(p = jv_val(p, e, depth + 1))) return NULL;
			p = jv_ws(p, e);
			if (p >= e) return NULL;
			if (*p == ',') { p++; continue; }
			return *p == close ? p + 1 : NULL;
		}
	}
	if (*p == '"') return jv_str(p, e);
	if (e - p >= 4 && (!strncmp(p, "true", 4) || !strncmp(p, "null", 4)))
		return p + 4;
	if (e - p >= 5 && !strncmp(p, "false", 5)) return p + 5;
	if (*p == '-' || (*p >= '0' && *p <= '9')) {
		for (p++; p < e && *p && strchr("0123456789.eE+-", *p); p++)
			;
		return p;
	}
	return NULL;
}

static int j_valid(const char *b, const char *e)
{
	const char *p = jv_ws(b, e);

	if (p >= e || *p != '{' || !(p = jv_val(p, e, 0))) return 0;
	return jv_ws(p, e) == e;
}

/* ---- the prompt ---------------------------------------------------------- */

enum { P_OK = 0, P_NO_MESSAGES = -1, P_TOO_LONG = -2, P_EMPTY = -3,
       P_PICTURE = -4 /* PIC_ERR says what */ };

/*
 * Turn the messages array into the model's own conversation format.
 *
 * THE MIDDLE TOKEN OF A TURN HEADER IS ORDINARY TEXT.
 * <|start_header_id|>user<|end_header_id|> is marker, word, marker, and getting
 * that wrong is what put a bare "assistant" into four rounds of board logs.
 *
 * A CONVERSATION THAT DOES NOT FIT IS REFUSED, NOT CUT. The old loop stopped
 * adding turns when the buffer was nearly full, which kept the oldest turns and
 * dropped the newest -- the question itself -- and then answered anyway.
 */
static int build_prompt(const char *body, const char *end, char *out, size_t max,
			size_t *plen)
{
	const char *msgs = j_find(body, end, "messages");
	static const char pic_role[] = "a picture goes in a user message, not "
				       "in the system prompt";
	size_t n = 0, k;
	int turns = 0;

	*plen = 0;
	J_TRUNC = 0;
	REQ_N = 0;
	PIC_ERR[0] = 0;
	if (!msgs || *msgs != '[') return P_NO_MESSAGES;

#define ADD(expr) do { k = (expr); if (k >= max - n) return P_TOO_LONG; \
		       n += k; } while (0)
	/*
	 * ANTHROPIC PUTS THE SYSTEM PROMPT AT THE TOP LEVEL, not in the
	 * messages array. Dropping it means ignoring every instruction a client
	 * like Claude Code sends, while looking like it worked.
	 */
	const char *sys = j_find(body, end, "system");
	if (sys && j_content(sys, end, CONTENT, PROMPT_MAX) > 0)
		ADD(chat_turn(out + n, max - n, CHAT, "system", CONTENT));
	/* some formats have no system turn, and the picture would go with it */
	if (REQ_N && !PIC_ERR[0])
		snprintf(PIC_ERR, sizeof(PIC_ERR), "%s", pic_role);

	const char *p = msgs + 1;
	int depth = 0, instr = 0;
	const char *obj = NULL;

	for (; p < end; p++) {
		if (instr) {
			if (*p == '\\') { p++; continue; }
			if (*p == '"') instr = 0;
			continue;
		}
		if (*p == '"') { instr = 1; continue; }
		if (*p == '{') { if (depth++ == 0) obj = p; continue; }
		if (*p == '}') {
			if (--depth == 0 && obj) {
				char role[32] = "user";
				int had = REQ_N;
				const char *r = j_find(obj, p + 1, "role");
				const char *c = j_find(obj, p + 1, "content");

				if (r) j_str(r, p + 1, role, sizeof(role));
				CONTENT[0] = 0;
				if (c) j_content(c, p + 1, CONTENT, PROMPT_MAX);
				if (REQ_N > had && !strcmp(role, "system") &&
				    !PIC_ERR[0])
					snprintf(PIC_ERR, sizeof(PIC_ERR), "%s",
						 pic_role);
				if (CONTENT[0] && strcmp(role, "system"))
					turns++;
				ADD(chat_turn(out + n, max - n, CHAT, role, CONTENT));
			}
			continue;
		}
		if (*p == ']' && depth == 0) break;
	}
	if (PIC_ERR[0]) return P_PICTURE;
	if (J_TRUNC) return P_TOO_LONG;
	if (!turns) return P_EMPTY;
	ADD(chat_open(out + n, max - n, CHAT, "assistant"));
#undef ADD
	*plen = n;
	return P_OK;
}

/*
 * PROMPT as tokens in IDS, which takes it apart: the text between the pictures
 * is tokenized a piece at a time, and -1 - k stands IMG_TOK times for picture
 * k. The count, or -1 when it does not fit.
 */
static int prompt_ids(void)
{
	char *p = PROMPT;
	/* -1: the file says whether a prompt begins with the start token */
	int n = 0, bos = -1;

	for (int k = 0; ; k++) {
		char *mark = strchr(p, PIC_MARK);
		int c;

		if (mark) *mark = 0;
		c = tokenizer_encode(M.tk, p, bos, IDS + n, IDS_MAX - n);
		if (c < 0) return -1;
		n += c;
		if (!mark) return n;
		if (IMG_TOK > (unsigned)(IDS_MAX - n)) return -1;
		for (unsigned u = 0; u < IMG_TOK; u++)
			IDS[n++] = -1 - k;
		bos = 0;
		p = mark + 1;
	}
}

/*
 * Read IDS[from..n) in: the text in chunks (llama_prompt_read), a picture's
 * rows one at a time, since a chunk's rows are looked up by token.
 */
static const float *read_prompt(int from, int n, int (*gone)(void *), void *arg,
				struct llama_prompt *all)
{
	const float *l = NULL;
	int i = from;

	memset(all, 0, sizeof(*all));
	while (i < n) {
		int j = i;

		if (IDS[i] >= 0) {
			struct llama_prompt pr;

			while (j < n && IDS[j] >= 0) j++;
			llama_prompt_plan(ST, &M, j - i, &pr);
			l = llama_prompt_read(ST, &M, IDS + i, j - i, gone, arg, &pr);
			all->done += pr.done;
			all->stopped = pr.stopped;
		} else {
			const float *rows = pic_rows(IDS[i]);
			int s = i;

			while (s > 0 && IDS[s - 1] == IDS[i]) s--;
			while (j < n && IDS[j] == IDS[i]) j++;
			for (; i < j && rows; i++) {
				size_t u = (size_t)(i - s) % IMG_TOK;

				if (!(u & 15) && gone(arg)) {
					all->stopped = 1;
					break;
				}
				l = llama_forward_embd(ST, rows + u * M.n_embd,
						       ST->pos);
				if (!l) break;
			}
			if (!rows) l = NULL;
		}
		if (all->stopped || !l) return NULL;
		i = j;
	}
	return l;
}

/* ---- http ---------------------------------------------------------------- */

static void hdr_status(FILE *f, const char *status, const char *ctype)
{
	out_printf(f, "HTTP/1.1 %s\r\nContent-Type: %s\r\n", status, ctype);
	/* so a page served from anywhere can talk to the board directly */
	fputs("Access-Control-Allow-Origin: *\r\n"
	      "Access-Control-Allow-Headers: *\r\n"
	      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
	      /* one request per connection; say so, or a keep-alive client
	       * waits for a second response that is never coming */
	      "Connection: close\r\n", f);
	if (!strcmp(ctype, "text/event-stream"))
		fputs("Cache-Control: no-cache\r\n", f);
	fputs("\r\n", f);
}

static void hdr(FILE *f, const char *ctype)
{
	hdr_status(f, "200 OK", ctype);
}

/*
 * An error in the dialect the client speaks. OpenAI's SDKs read error.message
 * and error.type; Anthropic's read type:"error" and error.type. A bare status
 * line with no body, which is what a 404 and a 500 used to be, shows up in a
 * front end as "unknown error".
 */
static void send_err(FILE *f, const char *status, int anth, const char *type,
		     const char *code, const char *fmt, ...)
	__attribute__((format(printf, 6, 7)));

static void send_err(FILE *f, const char *status, int anth, const char *type,
		     const char *code, const char *fmt, ...)
{
	char msg[512];
	va_list ap;

	va_start(ap, fmt);
	vsnprintf(msg, sizeof(msg), fmt, ap);
	va_end(ap);
	hdr_status(f, status, "application/json");
	if (anth) {
		out_printf(f, "{\"type\":\"error\",\"error\":{\"type\":\"%s\","
			   "\"message\":\"", type);
		j_escape(f, msg, strlen(msg));
		fputs("\"}}\n", f);
	} else {
		fputs("{\"error\":{\"message\":\"", f);
		j_escape(f, msg, strlen(msg));
		out_printf(f, "\",\"type\":\"%s\",\"param\":null,", type);
		if (code) out_printf(f, "\"code\":\"%s\"}}\n", code);
		else fputs("\"code\":null}}\n", f);
	}
	fprintf(stderr, "  %.3s %s\n", status, msg);
}

static void send_models(FILE *f, const char *path)
{
	const char *one = strstr(path, "/v1/models/");

	hdr(f, "application/json");
	/* GET /v1/models/NAME is what an SDK's models.retrieve() calls, and it
	 * wants the one object, not the list */
	if (one && one[11])
		out_printf(f, "{\"id\":\"%s\",\"object\":\"model\",\"created\":%ld,"
			   "\"owned_by\":\"charsiu\"}\n",
			MODEL_NAME, (long)time(NULL));
	else
		out_printf(f, "{\"object\":\"list\",\"data\":[{\"id\":\"%s\","
			   "\"object\":\"model\",\"created\":%ld,"
			   "\"owned_by\":\"charsiu\"}]}\n",
			MODEL_NAME, (long)time(NULL));
}

static void send_health(FILE *f)
{
	hdr(f, "application/json");
	out_printf(f, "{\"status\":\"ok\",\"model\":\"%s\",\"context\":%d,"
		   "\"images\":%s}\n", MODEL_NAME, N_CTX, SEES ? "true" : "false");
}

/* end of file is a half-close, not a hang-up: see src/peergone.h */
static int client_gone(int fd)
{
	return charsiu_peer_gone(fd);
}

/* the same question as llama_prompt_read asks it */
static int hung_up(void *fd)
{
	return client_gone(*(const int *)fd);
}

/* Anthropic clients ask how big a conversation is before sending it. */
static void count_tokens(FILE *f, const char *body, size_t blen)
{
	size_t plen;
	int n = 0, rc;

	if (!j_valid(body, body + blen)) {
		send_err(f, "400 Bad Request", 1, "invalid_request_error", NULL,
			 "the request body is not valid JSON");
		return;
	}
	rc = build_prompt(body, body + blen, PROMPT, PROMPT_MAX, &plen);
	/* the same refusal /v1/messages gives the same body: a count of 0
	 * for a request the server would not answer said it was fine */
	if (rc == P_NO_MESSAGES || rc == P_EMPTY) {
		send_err(f, "400 Bad Request", 1, "invalid_request_error", NULL,
			 rc == P_NO_MESSAGES ? "the request has no messages array"
					     : "messages has no text in it");
		return;
	}
	if (rc == P_PICTURE) {
		send_err(f, "400 Bad Request", 1, "invalid_request_error", NULL,
			 "%s", PIC_ERR);
		return;
	}
	if (rc == P_OK)
		n = prompt_ids();
	if (rc == P_TOO_LONG || n < 0) {
		send_err(f, "400 Bad Request", 1, "invalid_request_error", NULL,
			 "the conversation is longer than the %d-token context",
			 N_CTX);
		return;
	}
	hdr(f, "application/json");
	out_printf(f, "{\"input_tokens\":%d}\n", n);
}

/* ---- the reply, as it is written ----------------------------------------- */

#define N_STOP 8
#define STOP_LEN 128

/*
 * Every piece of text goes through here on its way to the client, for two
 * reasons the old loop did not have:
 *
 * STOP SEQUENCES. "stop" (OpenAI) and "stop_sequences" (Anthropic) were read by
 * nobody, so a client relying on them got the text past the point it asked to
 * end. Text that could be the start of a stop sequence is held back until the
 * next token says whether it is one, so the stop string itself never reaches
 * the client, streamed or not.
 *
 * WHOLE CHARACTERS. A token can end half way through a utf-8 character, a
 * Chinese one or an emoji, and a server-sent event carrying half a character is
 * not valid utf-8: strict clients drop the event or the stream. The tail of an
 * unfinished character waits for the token that completes it.
 */
struct emit {
	FILE *f;
	int anth, stream, gone, hit;      /* hit: 1 + the stop that matched */
	const char *id;
	long created;
	char pend[1024];
	size_t plen;
	char *acc;
	size_t alen, acap;
	char (*stops)[STOP_LEN];
	int nstop;
};

static void em_write(struct emit *e, const char *s, size_t n)
{
	if (!n || e->gone) return;
	if (!e->stream) {
		if (e->alen + n + 1 > e->acap) {
			size_t cap = (e->alen + n + 1) * 2;
			char *a = realloc(e->acc, cap);

			if (!a) return;
			e->acc = a;
			e->acap = cap;
		}
		memcpy(e->acc + e->alen, s, n);
		e->alen += n;
		return;
	}
	if (e->anth)
		fputs("event: content_block_delta\ndata: {\"type\":"
		      "\"content_block_delta\",\"index\":0,\"delta\":"
		      "{\"type\":\"text_delta\",\"text\":\"", e->f);
	else
		out_printf(e->f, "data: {\"id\":\"%s\",\"object\":"
			   "\"chat.completion.chunk\",\"created\":%ld,"
			   "\"model\":\"%s\",\"choices\":[{\"index\":0,"
			   "\"delta\":{\"content\":\"",
			e->id, e->created, MODEL_NAME);
	j_escape(e->f, s, n);
	fputs(e->anth ? "\"}}\n\n" : "\"},\"finish_reason\":null}]}\n\n", e->f);
	fflush(e->f);
	if (ferror(e->f)) e->gone = 1;
}

/* how much of s[0..n) ends on a character boundary */
static size_t utf8_whole(const char *s, size_t n)
{
	size_t i = n;
	int cont = 0, need;
	unsigned char c;

	while (i > 0 && cont < 3 && ((unsigned char)s[i - 1] & 0xc0) == 0x80) {
		i--;
		cont++;
	}
	if (i == 0) return n;
	c = (unsigned char)s[i - 1];
	need = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : c >= 0xc0 ? 2 : 1;
	if (need == 1 || cont + 1 >= need) return n;
	return i - 1;
}

static void em_text(struct emit *e, const char *s, size_t n)
{
	size_t safe, best = (size_t)-1;
	int which = -1;

	if (e->hit) return;
	if (n > sizeof(e->pend) - e->plen) {   /* cannot happen with a token */
		em_write(e, e->pend, e->plen);
		e->plen = 0;
		if (n > sizeof(e->pend)) { em_write(e, s, n); return; }
	}
	memcpy(e->pend + e->plen, s, n);
	e->plen += n;

	for (int i = 0; i < e->nstop; i++) {
		const char *m = memmem(e->pend, e->plen, e->stops[i],
				       strlen(e->stops[i]));

		if (m && (size_t)(m - e->pend) < best) {
			best = (size_t)(m - e->pend);
			which = i;
		}
	}
	if (which >= 0) {
		em_write(e, e->pend, best);
		e->plen = 0;
		e->hit = which + 1;
		return;
	}
	safe = e->plen;
	for (int i = 0; i < e->nstop; i++) {
		size_t sl = strlen(e->stops[i]);

		for (size_t k = sl - 1 < e->plen ? sl - 1 : e->plen; k > 0; k--)
			if (!memcmp(e->pend + e->plen - k, e->stops[i], k)) {
				if (e->plen - k < safe) safe = e->plen - k;
				break;
			}
	}
	safe = utf8_whole(e->pend, safe);
	em_write(e, e->pend, safe);
	memmove(e->pend, e->pend + safe, e->plen - safe);
	e->plen -= safe;
}

static void em_flush(struct emit *e)
{
	if (!e->hit) em_write(e, e->pend, e->plen);
	e->plen = 0;
}

/*
 * "stop": "x" or "stop": ["x", "y"], and Anthropic's "stop_sequences": [...].
 * Returns the count, or -1 with *why set.
 */
static int parse_stops(const char *body, const char *end,
		       char stops[N_STOP][STOP_LEN], const char **why)
{
	const char *v = j_find(body, end, "stop_sequences");
	int n = 0;

	if (!v || *v == 'n') v = j_find(body, end, "stop");
	if (!v || *v == 'n') return 0;          /* absent or null */
	if (*v == '"') {
		J_TRUNC = 0;
		j_str(v, end, stops[0], STOP_LEN);
		if (J_TRUNC) { *why = "a stop sequence is longer than 127 bytes"; return -1; }
		return stops[0][0] ? 1 : 0;
	}
	if (*v != '[') { *why = "stop must be a string or an array of strings"; return -1; }
	for (v++; v < end; ) {
		v = jv_ws(v, end);
		if (v < end && *v == ',') { v++; continue; }
		if (v >= end || *v == ']') break;
		if (*v != '"') { *why = "stop must be a string or an array of strings"; return -1; }
		if (n == N_STOP) { *why = "at most 8 stop sequences"; return -1; }
		J_TRUNC = 0;
		j_str(v, end, stops[n], STOP_LEN);
		if (J_TRUNC) { *why = "a stop sequence is longer than 127 bytes"; return -1; }
		if (stops[n][0]) n++;
		v = jv_str(v, end);
		if (!v) break;
	}
	return n;
}

/*
 * One generation loop, two dialects. `anth` selects Anthropic's /v1/messages
 * shape over OpenAI's /v1/chat/completions; everything between the two is the
 * wrapping, so duplicating the sampling loop to serve both would be two places
 * to get temperature and EOG wrong instead of one.
 */
static void chat(FILE *f, int fd, const char *body, size_t blen, int anth)
{
	const char *end = body + blen;
	int n_gen = 512, stream = 0, i, produced = 0, rc;
	long created = (long)time(NULL);
	static unsigned long reqno;
	char id[64];
	char stops[N_STOP][STOP_LEN];
	const char *why_bad = NULL;
	size_t plen;
	double t0 = now_s();

	snprintf(id, sizeof(id), "%s%ld%03lu", anth ? "msg_" : "chatcmpl-",
		 created, ++reqno % 1000);

	if (!j_valid(body, end)) {
		send_err(f, "400 Bad Request", anth, "invalid_request_error", NULL,
			 blen ? "the request body is not valid JSON"
			      : "the request has no body");
		return;
	}

	const char *v = j_find(body, end, "stream");
	if (v && !strncmp(v, "true", 4)) stream = 1;
	v = j_find(body, end, "max_tokens");
	if (!v || *v == 'n') v = j_find(body, end, "max_completion_tokens");
	/* strtol, not atoi: a 20-digit max_tokens overflowed int into a
	 * negative or arbitrary count; strtol saturates and the clamp holds */
	if (v && *v >= '0' && *v <= '9') {
		long l = strtol(v, NULL, 10);

		n_gen = l > 4096 ? 4096 : (int)l;
	}
	if (n_gen < 1) n_gen = 1;
	if (n_gen > 4096) n_gen = 4096;
	float temp = TEMP, top_p = TOP_P;
	v = j_find(body, end, "temperature");
	if (v && ((*v >= '0' && *v <= '9') || *v == '-' || *v == '.'))
		temp = (float)atof(v);
	v = j_find(body, end, "top_p");
	if (v && ((*v >= '0' && *v <= '9') || *v == '.')) {
		float t = (float)atof(v);

		if (t > 0.0f && t <= 1.0f) top_p = t;
	}
	/* "seed" makes a sampled reply repeatable; without it the stream of
	 * random numbers carries on from the last request */
	uint64_t rng, *rngp = &SEED;
	v = j_find(body, end, "seed");
	if (v && *v >= '0' && *v <= '9') {
		rng = strtoull(v, NULL, 10) + 1;
		rngp = &rng;
	}
	int nstop = parse_stops(body, end, stops, &why_bad);
	if (nstop < 0) {
		send_err(f, "400 Bad Request", anth, "invalid_request_error", NULL,
			 "%s", why_bad);
		return;
	}

	rc = build_prompt(body, end, PROMPT, PROMPT_MAX, &plen);
	if (rc == P_NO_MESSAGES || rc == P_EMPTY) {
		send_err(f, "400 Bad Request", anth, "invalid_request_error", NULL,
			 rc == P_NO_MESSAGES ? "the request has no messages array"
					     : "messages has no text in it");
		return;
	}
	if (rc == P_PICTURE) {
		send_err(f, "400 Bad Request", anth, "invalid_request_error", NULL,
			 "%s", PIC_ERR);
		return;
	}

	if (!ST) {
		ST = new_state();
		CACHED_N = 0;
	}
	if (!ST) {
		send_err(f, "500 Internal Server Error", anth, "api_error", NULL,
			 "no memory for a %d-token context", N_CTX);
		return;
	}
	npu_idle(0);                     /* the hold is back before the first token */

	int n_ids = rc == P_OK ? prompt_ids() : -1;
	if (n_ids < 1 || n_ids + 8 >= ST->n_ctx) {
		char what[96];

		if (n_ids >= 1)
			snprintf(what, sizeof(what), "%d tokens and the context "
				 "holds %d", n_ids, ST->n_ctx);
		else
			snprintf(what, sizeof(what), "longer than the %d-token "
				 "context", ST->n_ctx);
		send_err(f, "400 Bad Request", anth, "invalid_request_error",
			 "context_length_exceeded",
			 "the conversation is %s; send less history, or restart "
			 "charsiu serve with a larger context ([run] context in "
			 "config.ini)", what);
		return;
	}
	if (n_ids + n_gen >= ST->n_ctx) n_gen = ST->n_ctx - n_ids - 1;

	/* after the length is known to fit: the tower takes seconds */
	if (REQ_N) {
		int32_t pid[N_PIC];

		rc = pics_encode(pid, hung_up, &fd);
		if (rc == -2) {
			fprintf(stderr, "  client hung up during the pictures\n");
			return;
		}
		if (rc) {
			send_err(f, rc == -1 ? "400 Bad Request"
					     : "500 Internal Server Error", anth,
				 rc == -1 ? "invalid_request_error" : "api_error",
				 NULL, "%s", PIC_ERR);
			return;
		}
		for (i = 0; i < n_ids; i++)
			if (IDS[i] < 0) IDS[i] = pid[-1 - IDS[i]];
	}
	double tp = now_s();

	/*
	 * COMPARE THE TOKENS, DO NOT TRUST THE HISTORY. The client may edit,
	 * branch or truncate what it sends, so the only safe thing is the
	 * longest prefix that is IDENTICAL token for token. Anything after the
	 * first difference is recomputed, which is the same answer the old
	 * code gave -- it just no longer recomputes the part that matched.
	 *
	 * AND AT LEAST ONE TOKEN MUST BE FED, or there are no logits to
	 * sample from. Keeping all n would return whatever the last request
	 * left in the buffer.
	 */
	int keep = 0;
	/* the control, so a round can measure against the old behaviour
	 * without rebuilding: CHARSIU_NO_KV_REUSE throws the cache away the
	 * way this used to. */
	static int noreuse = -1;

	if (noreuse < 0)
		noreuse = charsiu_env_flag("CHARSIU_NO_KV_REUSE", 0);
	while (!noreuse && keep < CACHED_N && keep < n_ids - 1 &&
	       CACHED[keep] == IDS[keep])
		keep++;
	if (keep > ST->pos)
		keep = ST->pos;          /* never claim more than the cache holds */
	llama_cache_truncate(ST, keep);
	CACHED_N = keep;

	/*
	 * THE NEW PART, IN CHUNKS, from wherever the cache ends. The hang-up
	 * is asked about before each of them: a chunk is the least that can be
	 * given up, 160 tokens at most on the RK3576 and 512 on the RK356x.
	 * Whatever was read is in the cache, and is the next request's to keep.
	 */
	struct llama_prompt pr;
	const float *logits;

	logits = read_prompt(keep, n_ids, hung_up, &fd, &pr);
	CACHED_N = ST->pos;
	memcpy(CACHED + keep, IDS + keep,
	       (size_t)(CACHED_N - keep) * sizeof(*CACHED));
	if (pr.stopped) {
		fprintf(stderr, "  client hung up during the prompt, %d of %d "
			"new tokens read\n", CACHED_N - keep, n_ids - keep);
		return;
	}
	if (!logits) {
		send_err(f, "500 Internal Server Error", anth, "api_error", NULL,
			 "the model stopped after %d of %d prompt tokens",
			 CACHED_N, n_ids);
		return;
	}
	double t1 = now_s();

	struct emit e = { .f = f, .anth = anth, .stream = stream, .id = id,
			  .created = created, .stops = stops, .nstop = nstop };

	if (stream) hdr(f, "text/event-stream");
	if (stream && anth) {
		out_printf(f, "event: message_start\ndata: {\"type\":\"message_start\","
			   "\"message\":{\"id\":\"%s\",\"type\":\"message\","
			   "\"role\":\"assistant\",\"model\":\"%s\",\"content\":[],"
			   "\"stop_reason\":null,\"stop_sequence\":null,"
			   "\"usage\":{\"input_tokens\":%d,\"output_tokens\":0}}}\n\n",
			id, MODEL_NAME, n_ids);
		fputs("event: content_block_start\ndata: {\"type\":"
		      "\"content_block_start\",\"index\":0,\"content_block\":"
		      "{\"type\":\"text\",\"text\":\"\"}}\n\n", f);
		fflush(f);
	} else if (stream) {
		/* OpenAI's first chunk names the role; some clients wait for it */
		out_printf(f, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
			   "\"created\":%ld,\"model\":\"%s\",\"choices\":[{\"index\":0,"
			   "\"delta\":{\"role\":\"assistant\",\"content\":\"\"},"
			   "\"finish_reason\":null}]}\n\n", id, created, MODEL_NAME);
		fflush(f);
	}
	if (ferror(f)) e.gone = 1;

	int hit_eog = 0;

	for (i = 0; i < n_gen && !e.gone && !e.hit; i++) {
		int32_t tok = temp > 0.0f
			? llama_sample(logits, M.n_vocab, temp, top_p, rngp)
			: llama_argmax(logits, M.n_vocab);
		int len;
		const char *s;

		if (tokenizer_is_eog(M.tk, tok)) { hit_eog = 1; break; }
		s = tokenizer_decode(M.tk, tok, &len);
		if (!tokenizer_is_control(M.tk, tok) && len > 0)
			em_text(&e, s, (size_t)len);
		produced++;
		if (e.hit) break;
		if (client_gone(fd)) e.gone = 1;
		if (e.gone || ST->pos >= ST->n_ctx) break;
		logits = feed(tok);
		if (!logits) break;
	}
	em_flush(&e);
	double t2 = now_s();

	/* Both dialects distinguish "it finished" from "it ran out of room",
	 * and this reported "stop" either way, so a truncated answer looked
	 * complete to any client that checks. A stop sequence is a finish. */
	const char *why = anth ? (e.hit ? "stop_sequence" : hit_eog ? "end_turn"
								 : "max_tokens")
			       : (e.hit || hit_eog ? "stop" : "length");

	if (REQ_N)
		fprintf(stderr, "  %d picture%s, %.2f s in the tower\n", REQ_N,
			REQ_N == 1 ? "" : "s", tp - t0);
	fprintf(stderr, "  prompt %d tok (%d new, %d batched) %.2f s, "
		"reply %d tok %.1f s, %s\n",
		n_ids, n_ids - keep, pr.done, t1 - t0, produced, t2 - t1,
		e.gone ? "client hung up" : why);
	if (e.gone) { free(e.acc); return; }

	if (stream && anth) {
		fputs("event: content_block_stop\ndata: {\"type\":"
		      "\"content_block_stop\",\"index\":0}\n\n", f);
		out_printf(f, "event: message_delta\ndata: {\"type\":\"message_delta\","
			   "\"delta\":{\"stop_reason\":\"%s\",\"stop_sequence\":", why);
		if (e.hit) {
			fputc('"', f);
			j_escape(f, stops[e.hit - 1], strlen(stops[e.hit - 1]));
			fputc('"', f);
		} else {
			fputs("null", f);
		}
		out_printf(f, "},\"usage\":{\"output_tokens\":%d}}\n\n", produced);
		fputs("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n", f);
	} else if (stream) {
		out_printf(f, "data: {\"id\":\"%s\",\"object\":"
			   "\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
			   "\"choices\":[{\"index\":0,\"delta\":{},"
			   "\"finish_reason\":\"%s\"}],\"usage\":{"
			   "\"prompt_tokens\":%d,\"completion_tokens\":%d,"
			   "\"total_tokens\":%d}}\n\n"
			   "data: [DONE]\n\n", id, created, MODEL_NAME, why,
			n_ids, produced, n_ids + produced);
	} else if (anth) {
		hdr(f, "application/json");
		out_printf(f, "{\"id\":\"%s\",\"type\":\"message\","
			   "\"role\":\"assistant\",\"model\":\"%s\","
			   "\"content\":[{\"type\":\"text\",\"text\":\"",
			id, MODEL_NAME);
		j_escape(f, e.acc, e.alen);
		out_printf(f, "\"}],\"stop_reason\":\"%s\",\"stop_sequence\":", why);
		if (e.hit) {
			fputc('"', f);
			j_escape(f, stops[e.hit - 1], strlen(stops[e.hit - 1]));
			fputc('"', f);
		} else {
			fputs("null", f);
		}
		out_printf(f, ",\"usage\":{\"input_tokens\":%d,\"output_tokens\":%d}}\n",
			n_ids, produced);
	} else {
		hdr(f, "application/json");
		out_printf(f, "{\"id\":\"%s\",\"object\":\"chat.completion\","
			   "\"created\":%ld,\"model\":\"%s\",\"choices\":[{\"index\":0,"
			   "\"message\":{\"role\":\"assistant\",\"content\":\"",
			id, created, MODEL_NAME);
		j_escape(f, e.acc, e.alen);
		out_printf(f, "\"},\"finish_reason\":\"%s\"}],\"usage\":{"
			   "\"prompt_tokens\":%d,\"completion_tokens\":%d,"
			   "\"total_tokens\":%d}}\n",
			why, n_ids, produced, n_ids + produced);
	}
	fflush(f);
	free(e.acc);
}

/* a body bigger than this is not a conversation that fits any context here */
#define BODY_MAX (16u << 20)

/*
 * One line of the head, its newline with it. 1 is a line, 0 the end of what the
 * client sent, -1 a line that does not fit, -2 out of time. A read waits thirty
 * seconds at most (SO_RCVTIMEO), so the deadline can be missed by that much.
 */
static int rd_line(int fd, char *line, size_t max, double until)
{
	size_t n = 0;

	while (n + 1 < max) {
		if (now_s() > until) return -2;
		if (recv(fd, line + n, 1, 0) != 1) {
			line[n] = 0;
			return now_s() > until ? -2 : 0;
		}
		if (line[n++] == '\n') {
			line[n] = 0;
			return 1;
		}
	}
	return -1;
}

static void serve_one(int fd)
{
	FILE *f;
	char line[8192], method[16] = "", path[256] = "";
	size_t clen = 0;
	int expect = 0, chunked = 0, have_len = 0, bad_len = 0, r;
	/*
	 * A CLIENT THAT CONNECTS AND SAYS NOTHING used to hold the server
	 * forever: requests are served one at a time, so everyone behind it
	 * waited too. Thirty seconds to send the head of a request, thirty and
	 * one for every 64 KB to send its body, and sixty of waiting for it to
	 * take the reply. All for the whole of it: a timeout on each read alone
	 * let a byte every twenty seconds hold the server for good.
	 */
	double until = now_s() + 30;
	struct timeval tv = { .tv_sec = 30 };

	setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
	setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
	/* the stream is a name for the connection: the request is read with
	 * recv() (rd_line) and the reply written with send() (CONN, above) */
	f = fdopen(fd, "r+b");
	if (!f) { close(fd); return; }
	CONN.n = 0;
	CONN.err = 0;
	CONN.waited = 0;
	setvbuf(f, NULL, _IONBF, 0);

	/*
	 * A LINE LONGER THAN THE BUFFER IS REFUSED, not split: when the rest
	 * was just the CRLF the headers ended early, so a header after it
	 * (Content-Length) was taken as body.
	 */
	r = rd_line(fd, line, sizeof(line), until);
	if (!r) { fclose(f); return; }
	if (r == -1) goto too_long;
	if (r < 0) goto too_slow;
	sscanf(line, "%15s %255s", method, path);
	/* both are printed to the terminal the server runs in */
	for (char *q = method; *q; q++)
		if (*q <= 0x20 || *q >= 0x7f) *q = '?';
	for (char *q = path; *q; q++)
		if (*q <= 0x20 || *q >= 0x7f) *q = '?';
	while ((r = rd_line(fd, line, sizeof(line), until))) {
		if (r == -1) goto too_long;
		if (r < 0) goto too_slow;
		if (line[0] == '\r' || line[0] == '\n') break;
		if (!strncasecmp(line, "Content-Length:", 15)) {
			char *q = line + 15, *stop;
			unsigned long long v;

			while (*q == ' ' || *q == '\t') q++;
			v = strtoull(q, &stop, 10);
			while (*stop == ' ' || *stop == '\t') stop++;
			if (*q < '0' || *q > '9' ||
			    (*stop != '\r' && *stop != '\n') ||
			    (have_len && v != clen))
				bad_len = 1;
			/* saturated, or past size_t: over BODY_MAX either way */
			clen = v > BODY_MAX ? (size_t)BODY_MAX + 1 : (size_t)v;
			have_len = 1;
		} else if (!strncasecmp(line, "Expect:", 7) &&
			   strcasestr(line, "100-continue")) {
			expect = 1;
		} else if (!strncasecmp(line, "Transfer-Encoding:", 18) &&
			   strcasestr(line, "chunked")) {
			chunked = 1;
		}
	}
	int anth = strstr(path, "/messages") != NULL;

	if (!strcmp(method, "OPTIONS")) {
		hdr(f, "text/plain");
	} else if (!strcmp(method, "GET") && strstr(path, "/v1/models")) {
		send_models(f, path);
	} else if (!strcmp(method, "GET") &&
		   (!strcmp(path, "/health") || !strcmp(path, "/v1/health"))) {
		/* Nearly every client probes this before it will talk. */
		send_health(f);
	} else if (!strcmp(method, "GET") && !strcmp(path, "/")) {
		hdr(f, "text/plain");
		out_printf(f, "charsiu, model %s, context %d\n"
			   "POST /v1/chat/completions      (OpenAI)\n"
			   "POST /v1/messages              (Anthropic)\n"
			   "POST /v1/messages/count_tokens\n"
			   "GET  /v1/models   GET /health\n",
			MODEL_NAME, N_CTX);
	} else if (!strcmp(method, "POST") &&
		   (strstr(path, "/chat/completions") || strstr(path, "/messages"))) {
		char *body;
		size_t got = 0;

		if (bad_len) {
			send_err(f, "400 Bad Request", anth,
				 "invalid_request_error", NULL,
				 "Content-Length is not one number");
			fclose(f);
			return;
		}
		if (chunked) {
			send_err(f, "411 Length Required", anth,
				 "invalid_request_error", NULL,
				 "send the body with a Content-Length");
			fclose(f);
			return;
		}
		if (clen > BODY_MAX) {
			send_err(f, "413 Payload Too Large", anth,
				 "request_too_large", NULL,
				 "the most a body may have is %u bytes", BODY_MAX);
			fclose(f);
			return;
		}
		/*
		 * curl sends "Expect: 100-continue" with any body over a
		 * kilobyte and then waits a whole second for this line before
		 * sending it anyway: a second added to every long prompt.
		 */
		if (expect && clen) {
			fputs("HTTP/1.1 100 Continue\r\n\r\n", f);
			fflush(f);
		}
		body = malloc(clen + 1);
		if (!body) { fclose(f); return; }
		until = now_s() + 30 + (double)(clen >> 16);
		while (got < clen && now_s() < until) {
			long long k = (long long)recv(fd, body + got, clen - got, 0);

			if (k <= 0) break;
			got += (size_t)k;
		}
		body[got] = 0;
		fprintf(stderr, "  POST %s  %zu bytes\n", path, got);
		if (got < clen && now_s() >= until)
			send_err(f, "408 Request Timeout", anth,
				 "invalid_request_error", NULL,
				 "%zu of %zu bytes came in the time a body has",
				 got, clen);
		else if (got < clen)
			send_err(f, "400 Bad Request", anth, "invalid_request_error",
				 NULL, "the body ended after %zu of %zu bytes",
				 got, clen);
		/* count_tokens must be tested BEFORE /messages: it contains it. */
		else if (strstr(path, "/count_tokens"))
			count_tokens(f, body, got);
		else
			chat(f, fd, body, got, anth);
		free(body);
	} else {
		send_err(f, "404 Not Found", anth, "not_found_error", NULL,
			 "no %s %s here; GET / lists what there is", method, path);
	}
	fclose(f);
	return;
too_slow:
	send_err(f, "408 Request Timeout", 0, "invalid_request_error", NULL,
		 "the head of the request took over 30 seconds");
	fclose(f);
	return;
too_long:
	send_err(f, "431 Request Header Fields Too Large", 0,
		 "invalid_request_error", NULL,
		 "a request line or header is longer than %zu bytes",
		 sizeof(line) - 2);
	fclose(f);
}

static void usage(FILE *o)
{
	fprintf(o,
"usage: charsiu_serve MODEL.gguf [--port N] [--host ADDR] [-c CTX] [-t THREADS]\n"
"                     [--name NAME] [--mmproj FILE]\n"
"\n"
"  --port N      the port (default 11434, ollama's, so its clients just work)\n"
"  --host ADDR   the address to listen on (default 0.0.0.0, every interface;\n"
"                127.0.0.1 answers only on this machine)\n"
"  -c CTX        context in tokens, prompt and reply together (default 2048,\n"
"                or less when that keeps the whole model on the NPU)\n"
"  -t THREADS    CPU threads (CHARSIU_THREADS without it). Without either,\n"
"                one per CPU of the fast cluster on a big.LITTLE board, or\n"
"                one per CPU if CHARSIU_CPUS is set\n"
"  --name NAME   the model name clients see (default: the file's name)\n"
"  --mmproj FILE the vision tower, for a model that sees pictures (default:\n"
"                mmproj-MODEL.gguf beside the model, if there is one)\n"
"\n"
"endpoints\n"
"  POST /v1/chat/completions      OpenAI\n"
"  POST /v1/messages              Anthropic\n"
"  POST /v1/messages/count_tokens Anthropic\n"
"  GET  /v1/models  /v1/models/NAME  /health  /\n"
"\n"
"what a request may set\n"
"  messages        system, user and assistant turns; the text and pictures\n"
"                  of a content array (tool results are skipped)\n"
"  pictures        up to 8, jpeg, png, bmp or gif, as base64 in the request:\n"
"                  OpenAI's image_url with a data: URL, Anthropic's image with\n"
"                  a base64 source. A model without a vision tower, or an\n"
"                  http URL, is answered with a 400\n"
"  system          Anthropic's top-level system prompt\n"
"  stream          true: server-sent events, in either dialect\n"
"  max_tokens      default 512, at most 4096 (max_completion_tokens too)\n"
"  temperature     default 0, the most likely token every time\n"
"  top_p           default 0.9; only used when temperature is above 0\n"
"  seed            makes a sampled reply repeatable\n"
"  stop            OpenAI: a string or up to 8 (stop_sequences in Anthropic)\n"
"  Everything else is ignored, \"model\" included: the loaded model answers.\n"
"\n"
"One request at a time: the NPU is serial, so a second client waits its turn.\n"
"A client that hangs up stops its own reply. A conversation longer than the\n"
"context is refused with a 400, not cut. A follow-up that repeats the last\n"
"conversation only runs its new part through the model.\n");
}

/*
 * The vision tower: the file named, or mmproj-MODEL.gguf beside the model as
 * charsiu_run looks for it. A named one that cannot be used ends the start; a
 * found one is said and the server answers text, with NO_SIGHT for a picture.
 */
static int open_tower(const char *model, const char *named)
{
	const char *b = strrchr(model, '/'), *w = strrchr(model, '\\'), *why;
	char guess[1024], width[128];
	const char *file = named ? named : guess;

	if (w && (!b || w > b)) b = w;
	b = b ? b + 1 : model;
	snprintf(guess, sizeof(guess), "%.*smmproj-%s", (int)(b - model), model, b);
	if (!named && access(guess, R_OK)) {
		snprintf(NO_SIGHT, sizeof(NO_SIGHT), "%s does not see pictures: "
			 "it has no vision tower (mmproj-%s) beside it",
			 MODEL_NAME, b);
		return 0;
	}
	if (charsiu_vision_open(&VIS, file)) {
		why = charsiu_vision_why_not(&VIS);
		if (!why) why = "it cannot be used";
	} else if (charsiu_vision_width(&VIS) != M.n_embd) {
		snprintf(width, sizeof(width), "it makes %u wide embeddings and "
			 "the model takes %u, so it belongs to another model",
			 charsiu_vision_width(&VIS), M.n_embd);
		why = width;
	} else {
		SEES = 1;
		IMG_TOK = charsiu_vision_tokens(&VIS);
		fprintf(stderr, "  sees pictures: %u tokens each\n", IMG_TOK);
		return 0;
	}
	fprintf(stderr, "charsiu_serve: the vision tower %s: %s\n", file, why);
	snprintf(NO_SIGHT, sizeof(NO_SIGHT), "%s cannot see pictures here: its "
		 "vision tower did not load", MODEL_NAME);
	charsiu_vision_close(&VIS);
	return named ? -1 : 0;
}

int main(int argc, char **argv)
{
	/* before any positional argument is read: several of these tools take
	 * argv[1] straight through atoi, so an unrecognised --version becomes a
	 * dimension of ZERO submitted to the hardware. npu_slice_test did
	 * exactly that until this went in. */
	if (argc > 1 && !strcmp(argv[1], "--version")) {
		printf("%s\n", CHARSIU_BUILD);
		return 0;
	}
	const char *path = NULL, *mmproj = NULL;
	int port = 11434, i;   /* ollama's port, so existing clients just work */
	const char *host = "0.0.0.0";

	for (i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
			usage(stdout);
			return 0;
		}
		if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--host") && i + 1 < argc) host = argv[++i];
		else if (!strcmp(argv[i], "-c") && i + 1 < argc) { N_CTX = atoi(argv[++i]); CTX_AUTO = 0; }
		else if (!strcmp(argv[i], "-t") && i + 1 < argc) {
			/* as charsiu_run does: the pool reads it on first use */
			if (atoi(argv[++i]) > 0)
				setenv("CHARSIU_THREADS", argv[i], 1);
		}
		else if (!strcmp(argv[i], "--name") && i + 1 < argc) MODEL_NAME = argv[++i];
		else if (!strcmp(argv[i], "--mmproj") && i + 1 < argc) mmproj = argv[++i];
		else if (argv[i][0] != '-' && !path) path = argv[i];
		else {
			fprintf(stderr, "charsiu_serve: %s is not an option here\n\n",
				argv[i]);
			usage(stderr);
			return 2;
		}
	}
	if (!path) { usage(stderr); return 2; }
	if (port < 1 || port > 65535) {
		fprintf(stderr, "charsiu_serve: --port %d is not a port\n", port);
		return 2;
	}

	struct sockaddr_in a;

	memset(&a, 0, sizeof(a));
	a.sin_family = AF_INET;
	a.sin_port = htons((unsigned short)port);
	/* any address, not only the two the old test knew: a board with two
	 * interfaces can serve one of them, and a typo is an error, not every
	 * interface at once */
	if (inet_pton(AF_INET, host, &a.sin_addr) != 1) {
		fprintf(stderr, "charsiu_serve: --host %s is not an IPv4 address\n",
			host);
		return 2;
	}

	/* a client that hangs up mid-stream must not take the server with it */
	signal(SIGPIPE, SIG_IGN);

	/*
	 * A SHORT PROMPT GETS SHORT BUFFERS. The RK3576's per call costs are
	 * per byte owned, and here one long prompt has always been before: up
	 * to 32 rows take the small bank (small_m in src/npudev.c). 12 rows on
	 * Qwen3-0.6B, 0.10 -> 0.075 s; no value moves.
	 */
	setenv("CHARSIU_NPU_SMALL_M", "32", 0);

	fprintf(stderr, "charsiu_serve: loading %s\n", path);
	/* CHARSIU_WCACHE=1, as in charsiu_run */
	const char *wcache = charsiu_model_cache(path, NULL);

	if (llama_load(&M, path) < 0) return 1;
	charsiu_model_cache_prune(wcache);
	CHAT = chat_format_of(M.tk);
	fprintf(stderr, "  chat format: %s\n",
		CHAT == CHAT_PHI3  ? "phi3"  :
		CHAT == CHAT_GEMMA ? "gemma" :
		CHAT == CHAT_GEMMA4 ? "gemma4" :
		CHAT == CHAT_CHATML ? "chatml" : "llama3");
	if (!MODEL_NAME[0] || !strcmp(MODEL_NAME, "charsiu")) {
		/* the file name, after a / or (Windows) a \ */
		const char *b = strrchr(path, '/'), *w = strrchr(path, '\\');
		if (w && (!b || w > b)) b = w;
		MODEL_NAME = b ? b + 1 : path;
	}
	/*
	 * THE NAME GOES INTO JSON UNESCAPED ("model":"%s" in every reply), so
	 * nothing in it may need escaping. On Windows it was the whole path,
	 * "C:\npu\Qwen3...": \Q is no JSON escape, so no strict parser could
	 * read a chunk. A quote, backslash or control byte becomes _.
	 */
	{
		static char name[256];
		size_t i;

		snprintf(name, sizeof(name), "%s", MODEL_NAME);
		for (i = 0; name[i]; i++)
			if (name[i] == '"' || name[i] == '\\' || (unsigned char)name[i] < 0x20)
				name[i] = '_';
		MODEL_NAME = name;
	}
	if (N_CTX <= 0) N_CTX = (int)M.n_ctx_train;
	/* before the state, whose memory plan then counts what the tower took */
	if (open_tower(path, mmproj)) return 1;
	ST = new_state();
	if (!ST) { fprintf(stderr, "charsiu_serve: no room for %d tokens\n", N_CTX); return 1; }
	N_CTX = ST->n_ctx;     /* what the budget left of it */

	/* a prompt of N_CTX tokens is a few bytes a token; 64 is generous, and
	 * a larger request is refused as too long, never cut */
	PROMPT_MAX = (size_t)N_CTX * 64 + 65536;
	IDS_MAX = N_CTX + 16;
	CACHED_MAX = N_CTX + 16;
	PROMPT = malloc(PROMPT_MAX);
	CONTENT = malloc(PROMPT_MAX);
	IDS = malloc((size_t)IDS_MAX * sizeof(*IDS));
	CACHED = malloc((size_t)CACHED_MAX * sizeof(*CACHED));
	if (!PROMPT || !CONTENT || !IDS || !CACHED) {
		fprintf(stderr, "charsiu_serve: out of memory\n");
		return 1;
	}

	/*
	 * STAGE THE NPU NOW, not on the first request: twenty seconds of
	 * silence is acceptable at startup and is not acceptable in a reply.
	 *
	 * AND KEEP THE STATE IT WAS STAGED IN. This used to free it and make a
	 * new one, and the staged tensors live in the state, so the first
	 * request staged them all again. Giving the positions back is enough.
	 *
	 * On an NPU that batches a whole chunk goes through, and a short one,
	 * so the buffers of both exist too; on the CPU, and on the RK356x,
	 * where a chunk is 512 tokens of work, a few tokens do. No
	 * llama_prefill_hint: a hint would build the attention mirror for a
	 * prompt nobody sent.
	 */
	{
		struct llama_prompt pr;
		int n = tokenizer_encode(M.tk, "hello", 1, IDS, IDS_MAX), w = 4;

		llama_prompt_plan(ST, &M, ST->n_ctx, &pr);
		if (ST->pool.dev || ST->r88)
			w = pr.chunk;
		if (w > ST->n_ctx / 2)
			w = ST->n_ctx / 2 & ~3;
		if (n > 0) {
			for (i = n; i < w; i++)
				IDS[i] = IDS[i % n];
			if (w >= 2 && !getenv("CHARSIU_NO_BATCH_PREFILL"))
				llama_prefill_batch(ST, &M, IDS, w, 0);
			if (w >= 64 && !getenv("CHARSIU_NO_BATCH_PREFILL"))
				llama_prefill_batch(ST, &M, IDS, 32, 0);
			llama_forward(ST, IDS[0], ST->pos);
			llama_cache_truncate(ST, 0);
			/* every tensor has been through a forward pass, and
			 * the signal that ends a server runs no atexit */
			charsiu_model_cache_done();
		}
	}
	/*
	 * THE QoS HOLD IS FOR A REQUEST, NOT FOR THE PROCESS. Opening the
	 * NPU forbids the CPUs their deep idle states -- a quarter of decode
	 * on this board -- and a one-shot run closes the device minutes
	 * later. A server sits at accept() for hours between requests, and
	 * an idle board that cannot idle is a heater. Dropped here and around
	 * every request below; the hold is back before the first token.
	 */
	npu_idle(1);

	int s = socket(AF_INET, SOCK_STREAM, 0);
	int one = 1;

	setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	if (bind(s, (struct sockaddr *)&a, sizeof(a)) < 0) {
		fprintf(stderr, "charsiu_serve: %s:%d: %s%s\n", host, port,
			strerror(errno),
			errno == EADDRINUSE ? " (another charsiu serve or ollama? "
					      "try --port)" : "");
		return 1;
	}
	listen(s, 8);
	fprintf(stderr, "charsiu_serve: %s on http://%s:%d  (model %s, ctx %d)\n"
			"  one request at a time: the NPU is serial, so they queue\n",
		"ready", host, port, MODEL_NAME, N_CTX);
	if (ntohl(a.sin_addr.s_addr) >> 24 != 127)
		fprintf(stderr, "  there is no password, so anyone on the network "
				"can use it; --host 127.0.0.1 keeps it on this board\n");

	for (;;) {
		int c = accept(s, NULL, NULL);

		if (c < 0) {
			if (errno == EBADF || errno == EINVAL ||
			    errno == ENOTSOCK) {
				perror("charsiu_serve: accept");
				return 1;
			}
			/* one connection's error, or a shortage that passes:
			 * neither is a reason to stop serving */
			if (errno != EINTR && errno != ECONNABORTED)
				usleep(100000);
			continue;
		}
		serve_one(c);
		/* the request is answered: let the CPUs sleep until the next */
		npu_idle(1);
	}
	return 0;
}

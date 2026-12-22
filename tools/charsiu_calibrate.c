// SPDX-License-Identifier: GPL-2.0-or-later
/*
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 *
 * charsiu_calibrate -- make the int4 step table for a model, once.
 *
 *   charsiu_calibrate MODEL.gguf [-o OUT] [--text FILE] [--keep DIR]
 *   charsiu_calibrate --print-text      the calibration text compiled in
 *
 * llama_load runs this by itself (src/aclipcal.c) when an int4 run on the NPU
 * finds no table for its model; OUT defaults to the same cache path.
 *
 * It is the desk recipe that made release aclip-1, run in two child
 * processes so each pass starts from a clean environment and clean statics:
 *
 *   1. statistics: the CPU reference with the NPU's int4 quantiser (A16,
 *      group and K slice 1024) reads calib.txt token by token, as
 *      charsiu_ppl does (the first 400 tokens, at most), and CHARSIU_CALIB
 *      writes the mean x*x and mean x of every projection's input (.sq);
 *   2. the search: the same configuration with CHARSIU_NPU_W4_ACLIP on those
 *      statistics (MEAN=1) chooses every row's step and
 *      CHARSIU_NPU_W4_ACLIP_DUMP writes them;
 *
 * then the steps are sealed to the gguf's md5 and size, as tools/aclip_pack.py
 * does, and renamed into place. Every CHARSIU_* variable the caller had is
 * dropped from the children except the three that only place threads
 * (CHARSIU_THREADS, CHARSIU_CPUS, CHARSIU_POOL_CPUS): the CPU reference
 * gives the same bytes on any thread count and on the desk and the board
 * (tests/corpus/README.md), so the table is the desk's table.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "charsiu.h"
#include "charsiu_llm.h"

#ifndef CHARSIU_BUILD
#define CHARSIU_BUILD "unknown"
#endif

/* tests/corpus/calib.txt, byte for byte (make test checks its md5) */
static const unsigned char calib_txt[] = {
#include "calib_text.h"
};

/*
 * Seconds per billion weights, pass 1 and pass 2 (see eta() below).
 *
 *   desk     measured, 3 threads, pass 1 / pass 2 seconds:
 *              Qwen3-0.6B Q4_0     0.60 G   82.3 / 34.5
 *              gemma-3-1b Q8_0     1.00 G   91.9 / 44.3
 *              Llama-3.2-1B Q8_0   1.24 G  113.9 / 57.5
 *            (small matrices cost more a weight; the constants are between)
 *   RK3576   the desk times 2.0: r478's search on the TaishanPi 3M took ~70 s
 *            for 0.60 G against the desk's 34.5 (ondemand governor); pass 1
 *            is assumed to scale the same, NOT measured
 *   RK3588   0.55x the RK3576 (A76 against A72), NOT measured
 *
 * The program prints what each pass took; put a board's numbers here.
 */
#define CHARSIU_SELFCAL_P1_RK3576 225.0
#define CHARSIU_SELFCAL_P2_RK3576 105.0
#define CHARSIU_SELFCAL_P1_RK3588 125.0
#define CHARSIU_SELFCAL_P2_RK3588 58.0
#define CHARSIU_SELFCAL_P1_DESK   110.0
#define CHARSIU_SELFCAL_P2_DESK   50.0

#define CALIB_TOKENS 400        /* charsiu_ppl -n 400, as the desk ran it */
#define CALIB_CTX    512        /* charsiu_ppl's default context */

extern char **environ;

static double now_s(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* drop every CHARSIU_* but the thread placement, then the desk recipe */
static void desk_env(void)
{
	static const char *keep[] = { "CHARSIU_THREADS=", "CHARSIU_CPUS=",
				      "CHARSIU_POOL_CPUS=" };
	char name[128];
	int again = 1;
	/* the short last group (RK3588 int4 of a K the group does not
	 * divide, llama.c r88_weights_auto) changes the groups the steps are
	 * for, so it survives the clean environment */
	int tail = charsiu_env_flag("CHARSIU_NPU_W4_GROUP_TAIL", 0);

	while (again) {
		again = 0;
		for (char **e = environ; *e; e++) {
			const char *eq = strchr(*e, '=');
			size_t k, n;
			int kept = 0;

			if (strncmp(*e, "CHARSIU_", 8) || !eq)
				continue;
			for (k = 0; k < sizeof(keep) / sizeof(keep[0]); k++)
				if (!strncmp(*e, keep[k], strlen(keep[k])))
					kept = 1;
			if (kept)
				continue;
			n = (size_t)(eq - *e);
			if (n >= sizeof(name))
				continue;
			memcpy(name, *e, n);
			name[n] = '\0';
			unsetenv(name);
			again = 1;      /* environ moved under us */
			break;
		}
	}
	setenv("CHARSIU_NPU", "0", 1);
	setenv("CHARSIU_NPU_QUANT", "1", 1);
	setenv("CHARSIU_NPU_W4V", "1", 1);
	setenv("CHARSIU_NPU_KMAX", "1024", 1);
	setenv("CHARSIU_NPU_W4_GROUP", "1024", 1);
	setenv("CHARSIU_NPU_A16", "1", 1);
	setenv("CHARSIU_NO_WCACHE", "1", 1);
	setenv("CHARSIU_ACLIP_SELFCAL", "0", 1);
	/*
	 * AND THE CPU REFERENCE'S OWN DEFAULTS, NAMED. Release aclip-1 was
	 * recorded with an fp32 KV cache and the two-rounding attention; the
	 * runtime's defaults have since moved (KV16 on everywhere, PV_FMA on
	 * an RK3588) and move by SoC, so leaving them to the default made the
	 * statistics, and the steps, depend on the day and the board.
	 */
	setenv("CHARSIU_KV16", "0", 1);
	setenv("CHARSIU_ATTN_PV_FMA", "0", 1);
	setenv("CHARSIU_NPU3588_LATTN", "0", 1);
	/* and nothing beside the model decides for it: llama_load would
	 * otherwise take a <model>.gguf.aclip or .awq it finds there */
	setenv("CHARSIU_NPU_W4_ACLIP", "0", 1);
	setenv("CHARSIU_AWQ_STATS", "", 1);
	if (tail)
		setenv("CHARSIU_NPU_W4_GROUP_TAIL", "1", 1);
}

static int encode(struct llama_model *m, const char *text, size_t tlen,
		  int32_t **ids)
{
	struct tokenizer *tk = tokenizer_from_gguf(&m->gguf);
	int n;

	if (!tk)
		return -1;
	*ids = malloc((tlen + 8) * sizeof(**ids));
	if (!*ids) {
		tokenizer_free(tk);
		return -1;
	}
	n = tokenizer_encode(tk, text, 1, *ids, (int)(tlen + 8));
	tokenizer_free(tk);
	if (n > CALIB_TOKENS)
		n = CALIB_TOKENS;
	if (n > CALIB_CTX)
		n = CALIB_CTX;
	return n;
}

/*
 * One pass, in this (child) process. pass 1 reads the text and writes
 * <tmp>/cal and <tmp>/cal.sq; pass 2 searches and writes <tmp>/raw.aclip.
 * `prog` is the caller's stderr, for the progress line.
 */
static int run_pass(int pass, const char *model, const char *tmp,
		    const char *text, size_t tlen, int prog)
{
	struct llama_model m;
	struct llama_state *st;
	int32_t *ids = NULL;
	char p1[4200], p2[4200];
	int n, i;

	desk_env();
	snprintf(p1, sizeof(p1), "%s/cal", tmp);
	if (pass == 1) {
		setenv("CHARSIU_CALIB", p1, 1);
	} else {
		snprintf(p2, sizeof(p2), "%s/cal.sq", tmp);
		setenv("CHARSIU_NPU_W4_ACLIP", p2, 1);
		setenv("CHARSIU_NPU_W4_ACLIP_MEAN", "1", 1);
		snprintf(p2, sizeof(p2), "%s/raw.aclip", tmp);
		setenv("CHARSIU_NPU_W4_ACLIP_DUMP", p2, 1);
		snprintf(p2, sizeof(p2), "%s/err.txt", tmp);
		setenv("CHARSIU_NPU_W4_ACLIP_ERR", p2, 1);
	}
	if (llama_load(&m, model) < 0)
		return 3;
	n = encode(&m, text, tlen, &ids);
	if (n < 2)
		return 4;
	st = llama_state_new(&m, CALIB_CTX);
	if (!st)
		return 5;
	if (pass == 1) {
		/* charsiu_ppl's loop: positions 0 .. n-2, the last token is
		 * only ever a target */
		for (i = 0; i + 1 < n; i++) {
			if (!llama_forward(st, ids[i], i))
				return 6;
			if ((i & 7) == 7 || i + 2 == n)
				dprintf(prog, "\r  reading calibration text: "
					"%d/%d tokens ", i + 1, n - 1);
		}
		dprintf(prog, "\n");
	} else {
		/* every tensor is built, and searched, by the time one token
		 * has been through the model */
		if (!llama_forward(st, ids[0], 0))
			return 6;
	}
	llama_state_free(st);     /* pass 1: writes the statistics */
	llama_free(&m);
	free(ids);
	return 0;
}

/* run a pass in a child, its own chatter into <tmp>/passN.log */
static int child_pass(int pass, const char *model, const char *tmp,
		      const char *text, size_t tlen)
{
	char log[4200];
	pid_t pid;
	int st, prog;

	snprintf(log, sizeof(log), "%s/pass%d.log", tmp, pass);
	fflush(stdout);
	fflush(stderr);
	pid = fork();
	if (pid < 0)
		return -1;
	if (pid == 0) {
		int fd = open(log, O_WRONLY | O_CREAT | O_TRUNC, 0644);

		prog = dup(2);
		if (fd >= 0) {
			dup2(fd, 1);
			dup2(fd, 2);
			close(fd);
		}
		_exit(run_pass(pass, model, tmp, text, tlen, prog));
	}
	while (waitpid(pid, &st, 0) < 0 && errno == EINTR)
		;
	if (WIFEXITED(st) && WEXITSTATUS(st) == 0)
		return 0;
	fprintf(stderr, "charsiu_calibrate: pass %d failed (%s %d); its "
		"log:\n", pass, WIFEXITED(st) ? "status" : "signal",
		WIFEXITED(st) ? WEXITSTATUS(st) : WTERMSIG(st));
	{
		char cmd[4300];

		snprintf(cmd, sizeof(cmd), "tail -n 15 '%s' >&2", log);
		if (system(cmd)) { /* best effort */ }
	}
	return -1;
}

/* seal raw (an empty-text dump) to the model: the header aclip_pack.py writes */
static int seal(const char *model, const char *raw, const char *out,
		const char *note, int *ntensors)
{
	FILE *f = fopen(raw, "rb");
	unsigned char *buf = NULL;
	long size;
	size_t off, body;
	uint32_t tl;
	char md5[33], text[1024];
	struct stat sb;
	int ntens = 0, len;

	if (!f || fseek(f, 0, SEEK_END) || (size = ftell(f)) < 12) {
		if (f)
			fclose(f);
		return -1;
	}
	rewind(f);
	buf = malloc((size_t)size);
	if (!buf || fread(buf, 1, (size_t)size, f) != (size_t)size) {
		fclose(f);
		free(buf);
		return -1;
	}
	fclose(f);
	if (memcmp(buf, "CSACLIP2", 8)) {
		free(buf);
		return -1;
	}
	memcpy(&tl, buf + 8, 4);
	body = 12 + (size_t)tl;
	for (off = body; off < (size_t)size;) {
		uint64_t hd[3], ngrp;

		if (off + 104 > (size_t)size)
			break;
		memcpy(hd, buf + off + 80, sizeof(hd));
		ngrp = hd[2] ? (hd[1] + hd[2] - 1) / hd[2] : 1;
		off += 104 + 4 * hd[0] * ngrp;
		ntens++;
	}
	if (off != (size_t)size || !ntens) {
		fprintf(stderr, "charsiu_calibrate: %s is cut short\n", raw);
		free(buf);
		return -1;
	}
	if (stat(model, &sb) || charsiu_model_md5(model, md5)) {
		free(buf);
		return -1;
	}
	{
		const char *base = strrchr(model, '/');

		len = snprintf(text, sizeof(text),
			       "md5=%s size=%llu model=%s tensors=%d %s", md5,
			       (unsigned long long)sb.st_size,
			       base ? base + 1 : model, ntens, note);
	}
	if (len < 0 || (size_t)len >= sizeof(text)) {
		free(buf);
		return -1;
	}
	f = fopen(out, "wb");
	tl = (uint32_t)len;
	if (!f || fwrite("CSACLIP2", 1, 8, f) != 8 ||
	    fwrite(&tl, 4, 1, f) != 1 || fwrite(text, 1, tl, f) != tl ||
	    fwrite(buf + body, 1, (size_t)size - body, f) !=
		    (size_t)size - body ||
	    fflush(f) || fsync(fileno(f))) {
		if (f)
			fclose(f);
		free(buf);
		return -1;
	}
	fclose(f);
	free(buf);
	*ntensors = ntens;
	return 0;
}

/* mkdir -p for the directory part of path */
static void make_dirs(const char *path)
{
	char d[4096];
	char *p;

	snprintf(d, sizeof(d), "%s", path);
	p = strrchr(d, '/');
	if (!p)
		return;
	*p = '\0';
	for (p = d + 1; *p; p++)
		if (*p == '/') {
			*p = '\0';
			mkdir(d, 0755);
			*p = '/';
		}
	mkdir(d, 0755);
}

/*
 * How long this will take, from the weights the search walks (every 2-D
 * matrix, the head counted once) and seconds per billion of them on each
 * SoC. The RK3576 search figure is r478's (TaishanPi 3M, staging 70-78 s
 * against 4 s plain for Qwen3-0.6B's 0.60 G); the rest are desk ratios
 * until a board round measures them -- this program prints what it took,
 * which is that measurement.
 */
static double weights_g(const char *model)
{
	struct gguf g;
	double w = 0.0;
	int head = 0;

	if (gguf_open(&g, model) < 0)
		return 0.0;
	for (uint64_t i = 0; i < g.n_tensors; i++)
		if (!strcmp(g.t[i].name, "output.weight"))
			head = 1;
	for (uint64_t i = 0; i < g.n_tensors; i++) {
		const struct gguf_tensor *t = &g.t[i];

		if (t->n_dims != 2)
			continue;
		if (!strcmp(t->name, "token_embd.weight") && head)
			continue;
		w += (double)t->ne[0] * (double)t->ne[1];
	}
	gguf_close(&g);
	return w / 1e9;
}

static void eta(double wg, double *p1, double *p2)
{
	switch (charsiu_soc(NULL, 0)) {
	case CHARSIU_SOC_RK3576:
		*p1 = CHARSIU_SELFCAL_P1_RK3576 * wg;
		*p2 = CHARSIU_SELFCAL_P2_RK3576 * wg;
		break;
	case CHARSIU_SOC_RK3588:
		*p1 = CHARSIU_SELFCAL_P1_RK3588 * wg;
		*p2 = CHARSIU_SELFCAL_P2_RK3588 * wg;
		break;
	default:
		*p1 = CHARSIU_SELFCAL_P1_DESK * wg;
		*p2 = CHARSIU_SELFCAL_P2_DESK * wg;
		break;
	}
}

static int md5_hex_of(const unsigned char *b, size_t n, char out[33]);

/*
 * <out>.mix, what eight bits would buy each matrix (src/int8mix.c reads it):
 * the search's error record under a header naming the gguf. Written whole and
 * renamed, before the table, so a table never waits for a record.
 */
static int write_mix(const char *model, const char *err, const char *tmp,
		     const char *out)
{
	char md5[33], line[512], path[4300], to[4300];
	struct stat sb;
	FILE *in = fopen(err, "r"), *f;
	int bad, rows = 0;

	if (!in)
		return -1;
	snprintf(path, sizeof(path), "%s/mix", tmp);
	snprintf(to, sizeof(to), "%s.mix", out);
	f = stat(model, &sb) || charsiu_model_md5(model, md5) ? NULL
							     : fopen(path, "w");
	if (!f) {
		fclose(in);
		return -1;
	}
	fprintf(f, "charsiu-int8mix 1 md5=%s size=%llu\n", md5,
		(unsigned long long)sb.st_size);
	while (fgets(line, sizeof(line), in)) {
		fputs(line, f);
		rows++;
	}
	bad = ferror(in) || ferror(f) || fflush(f) || fsync(fileno(f)) || !rows;
	fclose(in);
	if (fclose(f) || bad || rename(path, to)) {
		unlink(path);
		return -1;
	}
	return 0;
}

int main(int argc, char **argv)
{
	const char *model = NULL, *out = NULL, *tfile = NULL, *keep = NULL;
	char outbuf[4096], tmp[4200], tmpout[4300], lock[4200], raw[4300];
	char md5[33], tmd5[33], note[512];
	char *text = (char *)calib_txt;
	size_t tlen = sizeof(calib_txt);
	double t0, t1, t2, wg, e1, e2;
	struct stat sb;
	int i, lfd, ntens = 0, rc = 1;

	for (i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--version")) {
			printf("%s\n", CHARSIU_BUILD);
			return 0;
		} else if (!strcmp(argv[i], "--print-text")) {
			fwrite(calib_txt, 1, sizeof(calib_txt), stdout);
			return 0;
		} else if (!strcmp(argv[i], "-o") && i + 1 < argc) {
			out = argv[++i];
		} else if (!strcmp(argv[i], "--text") && i + 1 < argc) {
			tfile = argv[++i];
		} else if (!strcmp(argv[i], "--keep") && i + 1 < argc) {
			keep = argv[++i];
		} else if (argv[i][0] == '-') {
			model = NULL;
			break;
		} else {
			model = argv[i];
		}
	}
	if (!model) {
		fprintf(stderr, "usage: charsiu_calibrate MODEL.gguf [-o OUT] "
			"[--text FILE] [--keep DIR]\n"
			"       charsiu_calibrate --print-text\n"
			"Makes MODEL's int4 step table (ACLIP) from the "
			"calibration text compiled in;\nOUT defaults to the "
			"cache path llama_load looks in.\n");
		return 2;
	}
	if (tfile) {
		FILE *f = fopen(tfile, "rb");
		long n;

		if (!f || fseek(f, 0, SEEK_END) || (n = ftell(f)) <= 0) {
			perror(tfile);
			return 1;
		}
		rewind(f);
		text = malloc((size_t)n + 1);
		if (!text || fread(text, 1, (size_t)n, f) != (size_t)n)
			return 1;
		fclose(f);
		tlen = (size_t)n;
	} else {
		text = malloc(tlen + 1);
		if (!text)
			return 1;
		memcpy(text, calib_txt, tlen);
	}
	text[tlen] = '\0';
	md5_hex_of((const unsigned char *)text, tlen, tmd5);

	if (stat(model, &sb) || charsiu_model_md5(model, md5)) {
		fprintf(stderr, "charsiu_calibrate: cannot read %s\n", model);
		return 1;
	}
	if (!out) {
		if (charsiu_aclip_cache_path(model, md5, outbuf,
					     sizeof(outbuf))) {
			fprintf(stderr, "charsiu_calibrate: no cache directory "
				"(HOME unset); pass -o\n");
			return 1;
		}
		out = outbuf;
	}
	make_dirs(out);

	/* two loads of one model calibrate once: the second waits, then
	 * finds the table */
	snprintf(lock, sizeof(lock), "%s.lock", out);
	lfd = open(lock, O_RDWR | O_CREAT, 0644);
	if (lfd >= 0 && flock(lfd, LOCK_EX | LOCK_NB)) {
		fprintf(stderr, "charsiu: another process is calibrating this "
			"model; waiting for it\n");
		flock(lfd, LOCK_EX);
	}
	if (!charsiu_aclip_sealed_for(out, md5, (unsigned long long)sb.st_size)
	    && !tfile) {
		fprintf(stderr, "charsiu: int4 step table already made: %s\n",
			out);
		return 0;
	}

	wg = weights_g(model);
	eta(wg, &e1, &e2);
	fprintf(stderr, "charsiu: calibrating int4 steps for this model, "
		"once: ~%.0f s (%.2f G weights; CHARSIU_ACLIP_SELFCAL=0 to "
		"skip)\n", e1 + e2, wg);

	if (keep) {
		snprintf(tmp, sizeof(tmp), "%s", keep);
		mkdir(tmp, 0755);
	} else {
		snprintf(tmp, sizeof(tmp), "%s.tmp.%ld", out, (long)getpid());
		if (mkdir(tmp, 0700)) {
			perror(tmp);
			return 1;
		}
	}
	snprintf(raw, sizeof(raw), "%s/raw.aclip", tmp);
	unlink(raw);
	{
		char ef[4300];

		snprintf(ef, sizeof(ef), "%s/err.txt", tmp);
		unlink(ef);
	}

	t0 = now_s();
	fprintf(stderr, "  pass 1 of 2: activation statistics (~%.0f s)\n",
		e1);
	if (child_pass(1, model, tmp, text, tlen))
		goto done;
	t1 = now_s();
	fprintf(stderr, "  pass 2 of 2: the step search (~%.0f s; pass 1 "
		"took %.1f s)\n", e2, t1 - t0);
	if (child_pass(2, model, tmp, text, tlen))
		goto done;
	t2 = now_s();

	snprintf(note, sizeof(note), "selfcal calib=%.8s mean=1 grp=1024 a16 "
		 "tok<=%d", tmd5, CALIB_TOKENS);
	snprintf(tmpout, sizeof(tmpout), "%s/sealed.aclip", tmp);
	{
		char ef[4300];

		snprintf(ef, sizeof(ef), "%s/err.txt", tmp);
		if (write_mix(model, ef, tmp, out))
			fprintf(stderr, "charsiu_calibrate: no %s.mix: every "
				"layer of this model stays int4 on an RK3576\n",
				out);
	}
	if (seal(model, raw, tmpout, note, &ntens) ||
	    rename(tmpout, out)) {
		fprintf(stderr, "charsiu_calibrate: cannot write %s (%s)\n",
			out, strerror(errno));
		goto done;
	}
	fprintf(stderr, "charsiu: int4 steps calibrated in %.1f s (pass 1 "
		"%.1f s, pass 2 %.1f s), %d tensors: %s\n", t2 - t0, t1 - t0,
		t2 - t1, ntens, out);
	rc = 0;
done:
	if (!keep) {
		char p[4300];
		static const char *junk[] = { "cal", "cal.sq", "cal.sq.ae", "raw.aclip",
					      "sealed.aclip", "err.txt", "mix", "pass1.log",
					      "pass2.log" };

		for (size_t j = 0; j < sizeof(junk) / sizeof(junk[0]); j++) {
			snprintf(p, sizeof(p), "%s/%s", tmp, junk[j]);
			unlink(p);
		}
		rmdir(tmp);
	}
	if (lfd >= 0)
		close(lfd);
	return rc;
}

/* ---- md5 of the calibration text, for the table's note ---- */

static const uint32_t K[64] = {
	0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a,
	0xa8304613, 0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be,
	0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340,
	0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
	0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8,
	0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c,
	0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
	0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
	0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92,
	0xffeff47d, 0x85845dd1, 0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1,
	0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
};
static const unsigned R[64] = {
	7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
	5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
	4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
	6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
};

static void md5_block(uint32_t h[4], const unsigned char *p)
{
	uint32_t w[16], a = h[0], b = h[1], c = h[2], d = h[3];

	for (int i = 0; i < 16; i++)
		w[i] = (uint32_t)p[4 * i] | (uint32_t)p[4 * i + 1] << 8 |
		       (uint32_t)p[4 * i + 2] << 16 |
		       (uint32_t)p[4 * i + 3] << 24;
	for (int i = 0; i < 64; i++) {
		uint32_t f, g, t;

		if (i < 16) { f = (b & c) | (~b & d); g = i; }
		else if (i < 32) { f = (d & b) | (~d & c); g = (5 * i + 1) & 15; }
		else if (i < 48) { f = b ^ c ^ d; g = (3 * i + 5) & 15; }
		else { f = c ^ (b | ~d); g = (7 * i) & 15; }
		t = d;
		d = c;
		c = b;
		f += a + K[i] + w[g];
		b += (f << R[i]) | (f >> (32 - R[i]));
		a = t;
	}
	h[0] += a; h[1] += b; h[2] += c; h[3] += d;
}

static int md5_hex_of(const unsigned char *b, size_t n, char out[33])
{
	uint32_t h[4] = { 0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476 };
	unsigned char tail[128];
	size_t full = n & ~(size_t)63, rest = n - full, tn;
	uint64_t bits = (uint64_t)n * 8;

	for (size_t i = 0; i < full; i += 64)
		md5_block(h, b + i);
	memset(tail, 0, sizeof(tail));
	memcpy(tail, b + full, rest);
	tail[rest] = 0x80;
	tn = rest + 1 + 8 <= 64 ? 64 : 128;
	for (int i = 0; i < 8; i++)
		tail[tn - 8 + i] = (unsigned char)(bits >> (8 * i));
	for (size_t i = 0; i < tn; i += 64)
		md5_block(h, tail + i);
	for (int i = 0; i < 16; i++)
		snprintf(out + 2 * i, 3, "%02x",
			 (h[i / 4] >> (8 * (i % 4))) & 0xff);
	return 0;
}

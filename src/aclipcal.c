// SPDX-License-Identifier: GPL-2.0-or-later
/*
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 *
 * A STEP TABLE FOR EVERY MODEL, NOT ONLY THE ONES WE PUBLISH.
 *
 * The int4 path's accuracy rests on the ACLIP step table (npuquant.c,
 * ACLIP_TABLE_MAGIC). Release aclip-1 carries one for most zoo files; any
 * other gguf ran on plain round-to-nearest steps, and Qwen3-0.6B Q4_0 on
 * those loops in a chat. So when an int4 run finds no table beside the
 * model, it makes one, once, and keeps it:
 *
 *   $CHARSIU_ACLIP_DIR, else $XDG_CACHE_HOME/charsiu/aclip, else
 *   ~/.cache/charsiu/aclip, then <model basename>.<model md5>.aclip
 *
 * NOT beside the model. <model>.gguf.aclip stays the published table and
 * nothing else: the RK3588 int4 default (r88_weights_auto) and the per-model
 * int8 mix (model_defaults) turn on only when that file validates for a model
 * they list, and a table made here must not look like one they validated. A
 * self-made table sets the int4 steps of a run that is int4 already: the
 * RK3576, or an RK3588 with CHARSIU_NPU3588_W4 on.
 *
 * The table is made by charsiu_calibrate, a separate program, so the search
 * runs in a fresh process in exactly the desk's configuration (the CPU
 * reference with the NPU's int4 quantiser, A16, group and K slice 1024) on
 * calib.txt, the calibration text compiled into it. Same code, same input,
 * same bytes as a desk-made table for the same file: tests/host_selfcal.sh
 * checks it against the published ones.
 *
 * CHARSIU_ACLIP_SELFCAL=0 opts out ([npu] aclip_selfcal = no in config.ini):
 * the run keeps the plain steps and says so.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "charsiu.h"
#include "charsiu_llm.h"

int charsiu_aclip_cache_path(const char *model, const char *md5, char *out,
			     size_t max)
{
	const char *dir = getenv("CHARSIU_ACLIP_DIR");
	const char *xdg = getenv("XDG_CACHE_HOME"), *home = getenv("HOME");
	const char *base = strrchr(model, '/');
	/* a table with short last groups is another table: its own name */
	const char *ext = charsiu_env_flag("CHARSIU_NPU_W4_GROUP_TAIL", 0)
			  ? "tail.aclip" : "aclip";
	int len;

	base = base ? base + 1 : model;
	if (dir && *dir)
		len = snprintf(out, max, "%s/%s.%s.%s", dir, base, md5, ext);
	else if (xdg && *xdg)
		len = snprintf(out, max, "%s/charsiu/aclip/%s.%s.%s", xdg,
			       base, md5, ext);
	else if (home && *home)
		len = snprintf(out, max, "%s/.cache/charsiu/aclip/%s.%s.%s",
			       home, base, md5, ext);
	else
		return -1;
	return len > 0 && (size_t)len < max ? 0 : -1;
}

/*
 * 0 when `table` is a step table sealed to a gguf of this md5 and size
 * (the "md5=... size=..." header aclip_pack.py and charsiu_calibrate write).
 */
int charsiu_aclip_sealed_for(const char *table, const char *md5,
			     unsigned long long size)
{
	char text[512], magic[8], want[33] = "";
	unsigned long long want_size = 0;
	uint32_t tl;
	FILE *f = fopen(table, "rb");
	const char *p, *q;

	if (!f)
		return -1;
	if (fread(magic, 1, sizeof(magic), f) != sizeof(magic) ||
	    memcmp(magic, "CSACLIP2", sizeof(magic)) ||
	    fread(&tl, sizeof(tl), 1, f) != 1) {
		fclose(f);
		return -1;
	}
	if (tl >= sizeof(text))
		tl = sizeof(text) - 1;
	tl = (uint32_t)fread(text, 1, tl, f);
	text[tl] = '\0';
	fclose(f);
	p = strstr(text, "md5=");
	q = strstr(text, "size=");
	if (p)
		sscanf(p + 4, "%32[0-9a-f]", want);
	if (q)
		want_size = strtoull(q + 5, NULL, 10);
	return strlen(want) == 32 && !strcmp(want, md5) && want_size == size
	       ? 0 : -1;
}

/* the calibrator: CHARSIU_CALIBRATE, beside this program, /opt/charsiu, PATH */
static void exec_calibrator(const char *model, const char *out)
{
	const char *env = getenv("CHARSIU_CALIBRATE");
	char self[PATH_MAX], cand[PATH_MAX + 32];
	ssize_t n;

	if (env && *env)
		execl(env, env, model, "-o", out, (char *)NULL);
	n = readlink("/proc/self/exe", self, sizeof(self) - 1);
	if (n > 0) {
		char *sl;

		self[n] = '\0';
		sl = strrchr(self, '/');
		if (sl) {
			*sl = '\0';
			snprintf(cand, sizeof(cand), "%s/charsiu_calibrate",
				 self);
			execl(cand, cand, model, "-o", out, (char *)NULL);
		}
	}
	execl("/opt/charsiu/charsiu_calibrate", "charsiu_calibrate", model,
	      "-o", out, (char *)NULL);
	execlp("charsiu_calibrate", "charsiu_calibrate", model, "-o", out,
	       (char *)NULL);
	fprintf(stderr, "charsiu: charsiu_calibrate is not installed (%s)\n",
		strerror(errno));
	_exit(127);
}

/*
 * Called by llama_load's aclip_auto when an int4 run has no table beside the
 * model and nothing in the environment chose the steps. Points
 * CHARSIU_NPU_W4_ACLIP at this model's own table, making it first if need be.
 */
int charsiu_aclip_selfcal(const char *model)
{
	const char *grp = getenv("CHARSIU_NPU_W4_GROUP");
	const char *kmax = getenv("CHARSIU_NPU_KMAX");
	char md5[33], out[PATH_MAX];
	struct stat sb;
	pid_t pid;
	int st;

	/* the desk's simulations keep meaning what they always meant: only
	 * a run that drives the NPU calibrates by itself */
	if (!charsiu_env_flag("CHARSIU_NPU", 0))
		return -1;
	/* on an RK3588 int4 runs only where r88_weights_auto chose it or the
	 * caller forced it (CHARSIU_NPU3588_W4); CHARSIU_NPU_W4V alone keeps
	 * that backend on int8, so there are no int4 steps to make */
	if (charsiu_soc(NULL, 0) == CHARSIU_SOC_RK3588 &&
	    !charsiu_env_flag("CHARSIU_NPU3588_W4", 0))
		return -1;
	if (stat(model, &sb) || charsiu_model_md5(model, md5))
		return -1;
	if (charsiu_aclip_cache_path(model, md5, out, sizeof(out)))
		return -1;
	if (!charsiu_aclip_sealed_for(out, md5,
				      (unsigned long long)sb.st_size)) {
		setenv("CHARSIU_NPU_W4_ACLIP", out, 1);
		charsiu_details_say("charsiu: int4 steps from this model's own "
			"calibration (%s); CHARSIU_NPU_W4_ACLIP=0 for the "
			"plain ones\n", out);
		return 0;
	}
	if (!charsiu_env_flag("CHARSIU_ACLIP_SELFCAL", 1)) {
		charsiu_details_say("charsiu: no int4 step table for this model "
			"and CHARSIU_ACLIP_SELFCAL=0: plain int4 steps, which "
			"can loop in a chat\n");
		return -1;
	}
	/* a table is made at group and K slice 1024 and applies only there */
	if ((grp && *grp && strcmp(grp, "1024")) ||
	    (kmax && *kmax && strcmp(kmax, "1024"))) {
		charsiu_details_say("charsiu: no int4 step table for this model, "
			"and one is made only for group and K slice 1024 "
			"(this run: %s): plain int4 steps\n",
			grp && *grp && strcmp(grp, "1024") ? grp : kmax);
		return -1;
	}
	fflush(stderr);
	pid = fork();
	if (pid < 0) {
		/* a port with no fork() ends here on every model: say so, the
		 * plain steps are what loops in a chat */
		fprintf(stderr, "charsiu: the int4 calibration could not start "
			"(%s): plain int4 steps, which can loop in a chat; put "
			"this model's step table at %s\n", strerror(errno), out);
		return -1;
	}
	if (pid == 0)
		exec_calibrator(model, out);
	while (waitpid(pid, &st, 0) < 0 && errno == EINTR)
		;
	if (WIFEXITED(st) && WEXITSTATUS(st) == 0 &&
	    !charsiu_aclip_sealed_for(out, md5,
				      (unsigned long long)sb.st_size)) {
		setenv("CHARSIU_NPU_W4_ACLIP", out, 1);
		charsiu_details_say("charsiu: int4 steps from this model's own "
			"calibration, kept for every later load; "
			"CHARSIU_NPU_W4_ACLIP=0 for the plain ones\n");
		return 0;
	}
	if (WIFEXITED(st) && WEXITSTATUS(st) == 0)
		fprintf(stderr, "charsiu: the int4 calibration wrote %s, and it "
			"is not sealed to this model: plain int4 steps this "
			"time\n", out);
	else
		fprintf(stderr, "charsiu: the int4 calibration did not finish "
			"(status %d): plain int4 steps this time\n",
			WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st));
	return -1;
}

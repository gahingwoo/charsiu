// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * chatcmd - the slash commands of a conversation. See chatcmd.h.
 *
 * WHAT IS NOT HERE, AND WHY. A thinking switch: the engine has no notion of
 * thinking, and the soft switches some models read are text a person can type
 * themselves. Changing the context in place: the state is built for one
 * context and the NPU tensors are staged against it, so /set context starts
 * the process again with -c, which is the same price as starting it by hand
 * and says so. Switching the model is the same restart, for the same reason.
 */

#define _GNU_SOURCE     /* environ, execvpe */

#include "chatcmd.h"
#include "charsiu.h"
#include "../src/pathname.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

struct cmd {
	const char *name;
	const char *args;       /* as the menu shows them */
	const char *help;
	int nargs;              /* le_item.args */
	int alias;              /* shown only when nothing else matches */
	int vision;             /* only for a model that sees */
};

static const struct cmd cmds[] = {
	{ "/help",   "",          "the commands and the keys", 0, 0, 0 },
	{ "/model",  "[NAME]",    "switch to another model; no name lists them",
	  1, 0, 0 },
	{ "/models", "",          "list the models here", 0, 0, 0 },
	{ "/clear",  "",          "start a new conversation, the model stays "
				  "loaded", 0, 0, 0 },
	{ "/retry",  "",          "answer the last message again", 0, 0, 0 },
	{ "/image",  "FILE [ASK]", "show the model a picture", 2, 0, 1 },
	{ "/set",    "[KEY VALUE]", "temp, top-p, context or system; alone, "
				  "shows them", 1, 0, 0 },
	{ "/stats",  "",          "speed of the last reply, context used",
	  0, 0, 0 },
	{ "/details", "",         "the technical lines of this load: memory, "
				  "weights, NPU", 0, 0, 0 },
	{ "/save",   "[FILE]",    "write this conversation to a file", 1, 0, 0 },
	{ "/load",   "FILE",      "carry on a saved conversation", 2, 0, 0 },
	{ "/bye",    "",          "leave (also /quit, /exit)", 0, 0, 0 },
	{ "/new",    "",          "same as /clear", 0, 1, 0 },
	{ "/quit",   "",          "same as /bye", 0, 1, 0 },
	{ "/exit",   "",          "same as /bye", 0, 1, 0 },
};
#define NCMDS ((int)(sizeof(cmds) / sizeof(cmds[0])))

static const struct {
	const char *key, *help;
} set_keys[] = {
	{ "temp",    "0 is greedy, the default; 0.7 varies the replies" },
	{ "top-p",   "with a temperature, sample from this much of the mass" },
	{ "context", "tokens; restarts with the model, the conversation goes" },
	{ "system",  "the system message; starts a new conversation" },
};
#define NKEYS ((int)(sizeof(set_keys) / sizeof(set_keys[0])))

/* "~/x" as a shell would read it; everything else as given */
static const char *tilde(const char *p, char *buf, size_t n)
{
	const char *home = getenv("HOME");

	if (p[0] == '~' && (p[1] == '/' || !p[1]) && home && *home) {
		snprintf(buf, n, "%s%s", home, p + 1);
		return buf;
	}
	return p;
}

/* ------------------------------------------------------------------ */
/* the conversation as text                                            */
/* ------------------------------------------------------------------ */

void chat_log_push(struct chat *c, const char *role, const char *text)
{
	struct chat_msg *m;

	if (c->nlog == c->caplog) {
		int n = c->caplog ? c->caplog * 2 : 16;
		struct chat_msg *v = realloc(c->log, (size_t)n * sizeof(*v));

		if (!v)
			return;
		c->log = v;
		c->caplog = n;
	}
	m = &c->log[c->nlog];
	snprintf(m->role, sizeof(m->role), "%s", role);
	m->text = strdup(text ? text : "");
	if (m->text)
		c->nlog++;
}

static void log_pop(struct chat *c)
{
	if (c->nlog)
		free(c->log[--c->nlog].text);
}

void chat_log_clear(struct chat *c)
{
	while (c->nlog)
		log_pop(c);
	c->replay = 0;
	c->last_ok = 0;
}

void chat_reply_add(struct chat *c, const char *s, int n)
{
	if (n <= 0)
		return;
	if (c->nreply + (size_t)n + 1 > c->capreply) {
		size_t cap = c->capreply ? c->capreply * 2 : 4096;
		char *b;

		while (cap < c->nreply + (size_t)n + 1)
			cap *= 2;
		b = realloc(c->reply, cap);
		if (!b)
			return;
		c->reply = b;
		c->capreply = cap;
	}
	memcpy(c->reply + c->nreply, s, (size_t)n);
	c->nreply += (size_t)n;
	c->reply[c->nreply] = 0;
}

size_t chat_history_need(const struct chat *c)
{
	size_t n = 0;
	int i;

	for (i = 0; i < c->nlog; i++)
		n += strlen(c->log[i].text) + 64;
	return n;
}

size_t chat_history_render(const struct chat *c, char *out, size_t max,
			   enum chat_fmt fmt)
{
	size_t k = 0;
	int i;

	for (i = 0; i < c->nlog && k < max; i++)
		k += chat_turn(out + k, max - k, fmt, c->log[i].role,
			       c->log[i].text);
	return k < max ? k : max;
}

/* ------------------------------------------------------------------ */
/* models                                                              */
/* ------------------------------------------------------------------ */

static int is_model_name(const char *n)
{
	size_t l = strlen(n);

	return l > 5 && !strcmp(n + l - 5, ".gguf") && strncmp(n, "mmproj", 6) &&
	       n[0] != '.';
}

static int cmp_str(const void *a, const void *b)
{
	return strcmp(path_name(*(char *const *)a), path_name(*(char *const *)b));
}

/*
 * The directories charsiu-lib.sh's model_dirs walks, user first, and the
 * directory the running model came from, so a model given by path has its
 * neighbours listed too.
 */
static void scan_models(struct chat *c)
{
	char dirs[4][1024];
	int nd = 0, d, i;
	const char *home = getenv("HOME");
	const char *ch = getenv("CHARSIU_HOME");

	for (i = 0; i < c->nmodels; i++)
		free(c->models[i]);
	free(c->models);
	c->models = NULL;
	c->nmodels = 0;

	if (getenv("CHARSIU_MODELS") && *getenv("CHARSIU_MODELS"))
		snprintf(dirs[nd++], sizeof(dirs[0]), "%s",
			 getenv("CHARSIU_MODELS"));
	else if (ch && *ch)
		snprintf(dirs[nd++], sizeof(dirs[0]), "%s/models", ch);
	else if (home && *home)
		snprintf(dirs[nd++], sizeof(dirs[0]), "%s/.charsiu/models", home);
	snprintf(dirs[nd++], sizeof(dirs[0]), "%s",
		 getenv("CHARSIU_SYS_MODELS") && *getenv("CHARSIU_SYS_MODELS")
		 ? getenv("CHARSIU_SYS_MODELS") : "/opt/charsiu/models");
	if (c->path) {
		const char *s = path_sep(c->path);

		if (s)
			snprintf(dirs[nd++], sizeof(dirs[0]), "%.*s",
				 (int)(s - c->path), c->path);
		else
			snprintf(dirs[nd++], sizeof(dirs[0]), ".");
	}

	for (d = 0; d < nd; d++) {
		DIR *dp = opendir(dirs[d]);
		struct dirent *de;

		if (!dp)
			continue;
		while ((de = readdir(dp))) {
			char full[5200];
			struct stat sb;
			int dup = 0;

			if (!is_model_name(de->d_name))
				continue;
			snprintf(full, sizeof(full), "%s/%s", dirs[d],
				 de->d_name);
			if (stat(full, &sb) || !S_ISREG(sb.st_mode))
				continue;
			/* the first directory to have a name wins, as in
			 * resolve_model */
			for (i = 0; i < c->nmodels; i++)
				if (!strcmp(path_name(c->models[i]), de->d_name))
					dup = 1;
			if (dup)
				continue;
			{
				char **v = realloc(c->models,
					(size_t)(c->nmodels + 1) * sizeof(*v));

				if (!v)
					break;
				c->models = v;
				v[c->nmodels] = strdup(full);
				if (v[c->nmodels])
					c->nmodels++;
			}
		}
		closedir(dp);
	}
	if (c->nmodels > 1)
		qsort(c->models, (size_t)c->nmodels, sizeof(*c->models),
		      cmp_str);
}

static int is_current(const struct chat *c, const char *p)
{
	return c->path && !strcmp(path_name(p), path_name(c->path));
}

static void size_note(const char *p, char *out, size_t n)
{
	struct stat sb;

	if (stat(p, &sb))
		snprintf(out, n, "?");
	else if (sb.st_size >= 1024LL * 1024 * 1024)
		snprintf(out, n, "%.1f GB", sb.st_size / 1073741824.0);
	else
		snprintf(out, n, "%lld MB", (long long)(sb.st_size >> 20));
}

/* a model by path, file name, or file name without .gguf */
static const char *find_model(struct chat *c, const char *name)
{
	struct stat sb;
	size_t l = strlen(name);
	int i;

	if (strchr(name, '/') && !stat(name, &sb) && S_ISREG(sb.st_mode))
		return name;
	for (i = 0; i < c->nmodels; i++) {
		const char *b = path_name(c->models[i]);

		if (!strcmp(b, name) ||
		    (strlen(b) == l + 5 && !strncmp(b, name, l) &&
		     !strcmp(b + l, ".gguf")))
			return c->models[i];
	}
	/* a unique prefix, case aside, is as good as the name */
	{
		const char *hit = NULL;
		int n = 0;

		for (i = 0; i < c->nmodels; i++)
			if (!strncasecmp(path_name(c->models[i]), name, l)) {
				hit = c->models[i];
				n++;
			}
		if (n == 1)
			return hit;
	}
	return NULL;
}

static void list_models(struct chat *c)
{
	int i;

	scan_models(c);
	if (!c->nmodels) {
		printf("[no models here; `charsiu pull` fetches one]\n");
		return;
	}
	for (i = 0; i < c->nmodels; i++) {
		char sz[32];

		size_note(c->models[i], sz, sizeof(sz));
		printf("  %s %-44s %8s\n", is_current(c, c->models[i]) ? "*" : " ",
		       path_name(c->models[i]), sz);
	}
	printf("[* is this one; /model NAME switches]\n");
}

/* ------------------------------------------------------------------ */
/* starting again: /model and /set context                             */
/* ------------------------------------------------------------------ */

/* the flags of charsiu_run that take a value, so the walk below skips it */
static int takes_value(const char *a)
{
	static const char *const v[] = {
		"-p", "-f", "--sys", "-n", "-c", "-t", "--temp", "--top-p",
		"--seed", "--logits", "--spec", "--batch-probe", "--hold-secs",
		"--repeat", "--cache-at", "--image", "--mmproj", NULL
	};
	int i;

	for (i = 0; v[i]; i++)
		if (!strcmp(a, v[i]))
			return 1;
	return 0;
}

/*
 * THE SAME PROGRAM, THE SAME ENVIRONMENT, ANOTHER MODEL OR CONTEXT. The
 * runner computed the environment from config.ini and none of it depends on
 * the model (what this process chose for this one and its memory is left out,
 * llama_env_ours), so starting this binary again with the model swapped is exactly
 * what `charsiu run NAME` would have done -- stdin, stdout and the runner's
 * progress pipe on stderr all carry over. The first question, a picture and
 * a tower given for the old model do not.
 */
static void restart(struct chat *c, const char *model, int ctx)
{
	char **nv = calloc((size_t)c->argc + 16, sizeof(*nv));
	char cbuf[32], tbuf[32], pbuf[32];
	int i, k = 0, seen_path = 0;
	size_t ne = 0, e = 0;
	char **env;

	while (environ[ne])
		ne++;
	env = calloc(ne + 1, sizeof(*env));
	if (!nv || !env) {
		free(nv);
		free(env);
		return;
	}
	for (size_t j = 0; j < ne; j++)
		if (!llama_env_ours(environ[j]))
			env[e++] = environ[j];
	nv[k++] = c->argv[0];
	nv[k++] = (char *)(model ? model : c->path);
	for (i = 1; i < c->argc; i++) {
		const char *a = c->argv[i];

		if (a[0] != '-' && !seen_path) {
			seen_path = 1;          /* the model */
			continue;
		}
		if (takes_value(a) && i + 1 < c->argc) {
			if (!strcmp(a, "-p") || !strcmp(a, "-f") ||
			    !strcmp(a, "--image") || !strcmp(a, "--sys") ||
			    !strcmp(a, "--temp") || !strcmp(a, "--top-p") ||
			    (!strcmp(a, "--mmproj") && model) ||
			    (!strcmp(a, "-c") && ctx > 0)) {
				i++;
				continue;
			}
			nv[k++] = c->argv[i++];
			nv[k++] = c->argv[i];
			continue;
		}
		nv[k++] = (char *)a;
	}
	if (ctx > 0) {
		snprintf(cbuf, sizeof(cbuf), "%d", ctx);
		nv[k++] = "-c";
		nv[k++] = cbuf;
	}
	snprintf(tbuf, sizeof(tbuf), "%g", (double)*c->temp);
	snprintf(pbuf, sizeof(pbuf), "%g", (double)*c->top_p);
	nv[k++] = "--temp";
	nv[k++] = tbuf;
	nv[k++] = "--top-p";
	nv[k++] = pbuf;
	if (*c->sys && **c->sys) {
		nv[k++] = "--sys";
		nv[k++] = (char *)*c->sys;
	}
	nv[k] = NULL;

	/*
	 * NOTHING OF THE OLD MODEL CROSSES. The NPU and the latency request are
	 * opened close-on-exec already; the gguf's own descriptor is not, and
	 * would stay open in the new process for nothing. Marked rather than
	 * closed, so a failed exec leaves this conversation working.
	 */
	{
		long most = sysconf(_SC_OPEN_MAX);
		int fd;

		if (most < 0 || most > 65536)
			most = 65536;
		for (fd = 3; fd < most; fd++)
			fcntl(fd, F_SETFD, FD_CLOEXEC);
	}
	fflush(stdout);
	fflush(stderr);
	le_restore();
	execve("/proc/self/exe", nv, env);
	execvpe(c->argv[0], nv, env);
	printf("[could not start again: %s]\n", strerror(errno));
	free(nv);
	free(env);
}

/* ------------------------------------------------------------------ */
/* /save and /load                                                     */
/* ------------------------------------------------------------------ */

/*
 * The file is plain text a person can read and edit:
 *
 *   # charsiu conversation
 *   # model Qwen3-0.6B-Q4_0.gguf
 *   --- system
 *   You are a helpful assistant.
 *   --- user
 *   ...
 *   --- assistant
 *   ...
 *
 * A line of a message that would read as a marker, or that starts with a
 * backslash, is written with one more backslash in front.
 */
static void put_block(FILE *f, const char *role, const char *text)
{
	const char *p = text;

	fprintf(f, "--- %s\n", role);
	while (*p) {
		const char *nl = strchr(p, '\n');
		size_t n = nl ? (size_t)(nl - p) : strlen(p);

		if (!strncmp(p, "--- ", 4) || p[0] == '\\')
			fputc('\\', f);
		fwrite(p, 1, n, f);
		fputc('\n', f);
		p += n + (nl ? 1 : 0);
		if (!nl)
			break;
	}
}

static void cmd_save(struct chat *c, const char *arg)
{
	char def[64], tb[1024];
	const char *fn = arg;
	FILE *f;
	int i;

	if (!fn || !*fn) {
		time_t t = time(NULL);
		struct tm tm;

		localtime_r(&t, &tm);
		strftime(def, sizeof(def), "charsiu-chat-%Y%m%d-%H%M%S.txt", &tm);
		fn = def;
	}
	if (!c->nlog) {
		printf("[nothing to save yet]\n");
		return;
	}
	fn = tilde(fn, tb, sizeof(tb));
	f = fopen(fn, "w");
	if (!f) {
		printf("[cannot write %s: %s]\n", fn, strerror(errno));
		return;
	}
	fprintf(f, "# charsiu conversation\n# model %s\n",
		c->path ? path_name(c->path) : "?");
	if (*c->sys && **c->sys)
		put_block(f, "system", *c->sys);
	for (i = 0; i < c->nlog; i++)
		put_block(f, c->log[i].role, c->log[i].text);
	if (fclose(f)) {
		printf("[cannot write %s: %s]\n", fn, strerror(errno));
		return;
	}
	printf("[%d messages saved to %s]\n", c->nlog, fn);
}

static char *load_sys;   /* the system message of the loaded file */

static void cmd_load(struct chat *c, const char *fn)
{
	FILE *f;
	char *ln = NULL, *cur = NULL, role[16] = "";
	size_t cap = 0, ncur = 0;
	ssize_t r;
	struct chat_msg *v = NULL;
	int nv = 0, bad = 0, i;
	char *sysmsg = NULL;
	char tb[1024];

	if (!fn || !*fn) {
		printf("[/load FILE: a file /save wrote]\n");
		return;
	}
	fn = tilde(fn, tb, sizeof(tb));
	f = fopen(fn, "r");
	if (!f) {
		printf("[cannot read %s: %s]\n", fn, strerror(errno));
		return;
	}
	for (;;) {
		r = getline(&ln, &cap, f);
		/* a marker, or the end, closes the block before it */
		if (r < 0 || !strncmp(ln, "--- ", 4)) {
			if (role[0]) {
				while (ncur && cur[ncur - 1] == '\n')
					cur[--ncur] = 0;
				if (!strcmp(role, "system")) {
					free(sysmsg);
					sysmsg = cur ? cur : strdup("");
				} else {
					struct chat_msg *nvv = realloc(v,
						(size_t)(nv + 1) * sizeof(*v));

					if (!nvv) {
						bad = 1;
						break;
					}
					v = nvv;
					snprintf(v[nv].role, sizeof(v[nv].role),
						 "%s", role);
					v[nv].text = cur ? cur : strdup("");
					nv++;
				}
				cur = NULL;
				ncur = 0;
			}
			if (r < 0)
				break;
			ln[strcspn(ln, "\r\n")] = 0;
			if (strcmp(ln + 4, "user") && strcmp(ln + 4, "assistant") &&
			    strcmp(ln + 4, "system")) {
				bad = 1;
				break;
			}
			snprintf(role, sizeof(role), "%s", ln + 4);
			continue;
		}
		if (!role[0]) {
			if (ln[0] == '#' || ln[0] == '\n')
				continue;
			bad = 1;
			break;
		}
		{
			const char *p = ln[0] == '\\' ? ln + 1 : ln;
			size_t n = strlen(p);
			char *nb = realloc(cur, ncur + n + 1);

			if (!nb) {
				bad = 1;
				break;
			}
			cur = nb;
			memcpy(cur + ncur, p, n + 1);
			ncur += n;
		}
	}
	free(ln);
	free(cur);
	fclose(f);
	if (bad || !nv) {
		printf("[%s is not a conversation /save wrote]\n", fn);
		for (i = 0; i < nv; i++)
			free(v[i].text);
		free(v);
		free(sysmsg);
		return;
	}

	chat_log_clear(c);
	for (i = 0; i < nv; i++) {
		chat_log_push(c, v[i].role, v[i].text);
		free(v[i].text);
	}
	free(v);
	if (sysmsg) {
		free(load_sys);
		load_sys = sysmsg;
		*c->sys = load_sys;
	}
	llama_cache_truncate(c->st, 0);
	*c->conv = 0;
	c->replay = 1;
	c->img_pending = 0;
	printf("[%d messages loaded from %s; the next message carries on from "
	       "them]\n", c->nlog, fn);
	/* where it left off, so the next message has something to answer */
	for (i = c->nlog > 2 ? c->nlog - 2 : 0; i < c->nlog; i++) {
		const char *t = c->log[i].text;
		int n = (int)strlen(t);

		printf("%s %.*s%s\n", !strcmp(c->log[i].role, "user") ? ">" : " ",
		       n > 300 ? 300 : n, t, n > 300 ? " ..." : "");
	}
}

/* ------------------------------------------------------------------ */
/* /image                                                              */
/* ------------------------------------------------------------------ */

static int cmd_image(struct chat *c, char *arg, char *line, size_t linesz)
{
	char file[1024];
	const char *ask;
	size_t n;

	if (!c->sees) {
		printf("[this model does not see pictures: there is no %s "
		       "beside it]\n", path_name(c->mmproj));
		return CHAT_DONE;
	}
	while (*arg == ' ')
		arg++;
	n = strcspn(arg, " ");
	if (!n) {
		printf("[/image FILE, then the question or the next message "
		       "asks about it]\n");
		return CHAT_DONE;
	}
	{
		char raw[1024], tb[1024];

		snprintf(raw, sizeof(raw), "%.*s", (int)n, arg);
		snprintf(file, sizeof(file), "%s", tilde(raw, tb, sizeof(tb)));
	}
	ask = arg + n;
	while (*ask == ' ')
		ask++;

	if (!*c->have_vision) {
		if (charsiu_vision_open(c->vis, c->mmproj)) {
			printf("[the vision tower %s would not open: %s]\n",
			       path_name(c->mmproj), charsiu_vision_why_not(c->vis));
			return CHAT_DONE;
		}
		if (charsiu_vision_width(c->vis) != c->m->n_embd) {
			printf("[%s makes %u wide embeddings and the model takes "
			       "%u; it belongs to a different model]\n",
			       path_name(c->mmproj), charsiu_vision_width(c->vis),
			       c->m->n_embd);
			charsiu_vision_close(c->vis);
			return CHAT_DONE;
		}
		*c->have_vision = 1;
	}
	{
		char err[256] = "";
		float *px = charsiu_image_load(file, c->vis->image_size, err,
					       sizeof(err));
		unsigned nt;
		float *e;

		if (!px) {
			printf("[%s]\n", err[0] ? err : "the picture would not load");
			return CHAT_DONE;
		}
		charsiu_vision_normalise(c->vis, px);
		nt = charsiu_vision_tokens(c->vis);
		e = malloc((size_t)nt * c->m->n_embd * sizeof(float));
		if (!e || charsiu_vision_encode(c->vis, px, e)) {
			printf("[the tower would not run]\n");
			free(e);
			free(px);
			return CHAT_DONE;
		}
		free(px);
		free(*c->img_embd);
		*c->img_embd = e;
		*c->img_tok = nt;
	}
	c->img_pending = 1;
	c->img_slash = 1;
	if (!*ask) {
		printf("[%s is %u tokens; the next message asks about it]\n",
		       path_name(file), *c->img_tok);
		return CHAT_DONE;
	}
	snprintf(line, linesz, "%s", ask);
	return CHAT_TEXT;
}

/* ------------------------------------------------------------------ */
/* the rest                                                            */
/* ------------------------------------------------------------------ */

static void cmd_help(const struct chat *c)
{
	int i;

	printf("Commands (type / to see them under the line):\n");
	for (i = 0; i < NCMDS; i++) {
		char lab[64];

		if (cmds[i].alias || (cmds[i].vision && !c->sees))
			continue;
		snprintf(lab, sizeof(lab), "%s%s%s", cmds[i].name,
			 cmds[i].args[0] ? " " : "", cmds[i].args);
		printf("  %-22s %s\n", lab, cmds[i].help);
	}
	printf("Keys: Tab or Enter completes a command, Esc closes the menu.\n"
	       "  Up/Down: earlier messages. Left/Right, Home/End, Ctrl-A/E "
	       "move;\n"
	       "  Ctrl-U, Ctrl-K, Ctrl-W delete. Ctrl-C clears the line, and "
	       "on an\n"
	       "  empty line leaves; while a reply prints, it stops the reply. "
	       "Ctrl-D\n"
	       "  on an empty line leaves.\n");
}

static void cmd_stats(const struct chat *c)
{
	const char *th = getenv("CHARSIU_THREADS");

	if (!c->s_ok) {
		printf("[no reply yet]\n");
	} else {
		printf("last reply   %d tokens in %.2f s, %.1f tok/s%s\n",
		       c->s_gen_tok, c->s_gen_ms / 1000.0,
		       c->s_gen_tok * 1000.0 / (c->s_gen_ms > 0 ? c->s_gen_ms : 1),
		       c->s_stopped ? " (stopped)" : "");
		printf("its prompt   %d tokens in %.2f s, %.1f tok/s\n",
		       c->s_prompt_tok, c->s_prompt_ms / 1000.0,
		       c->s_prompt_tok * 1000.0 /
		       (c->s_prompt_ms > 0 ? c->s_prompt_ms : 1));
	}
	printf("context      %d of %d tokens used\n", c->st->pos, c->st->n_ctx);
	printf("model        %s\n", c->path ? path_name(c->path) : "?");
	printf("sampling     temp %g%s, top-p %g; threads %s\n",
	       (double)*c->temp, *c->temp > 0.0f ? "" : " (greedy)",
	       (double)*c->top_p, th && *th ? th : "default");
}

/*
 * THE LINES THE SHORT SENTENCES STAND FOR, recorded at load (charsiu.h,
 * charsiu_details_add): the memory plan, the weight width and steps, how many
 * tensors reached the NPU. A model that loaded with nothing to explain on the
 * CPU has none, and says so.
 */
static void cmd_details(void)
{
	unsigned n = charsiu_details_count();

	if (!n) {
		printf("[no technical lines were recorded for this load]\n");
		return;
	}
	printf("Technical details of this load:\n");
	for (unsigned i = 0; i < n; i++)
		printf("  %s\n", charsiu_details_line(i));
}

static void show_settings(const struct chat *c)
{
	printf("  temp     %g%s\n", (double)*c->temp,
	       *c->temp > 0.0f ? "" : "  (greedy)");
	printf("  top-p    %g\n", (double)*c->top_p);
	printf("  context  %d\n", c->st->n_ctx);
	printf("  system   %s\n", *c->sys && **c->sys ? *c->sys : "(none)");
}

static char *set_sys;

static void cmd_set(struct chat *c, char *arg)
{
	char key[32];
	char *val;
	size_t n;

	while (*arg == ' ')
		arg++;
	n = strcspn(arg, " ");
	if (!n) {
		show_settings(c);
		printf("[/set KEY VALUE changes one]\n");
		return;
	}
	snprintf(key, sizeof(key), "%.*s", (int)n, arg);
	val = arg + n;
	while (*val == ' ')
		val++;

	if (!strcmp(key, "system")) {
		free(set_sys);
		set_sys = strdup(val);
		if (!set_sys)
			return;
		*c->sys = set_sys;
		llama_cache_truncate(c->st, 0);
		*c->conv = 0;
		chat_log_clear(c);
		c->img_pending = 0;
		printf("[the system message is %s; a new conversation "
		       "starts]\n", *val ? "set" : "off");
		return;
	}
	if (!*val) {
		printf("[/set %s needs a value]\n", key);
		return;
	}
	if (!strcmp(key, "temp") || !strcmp(key, "temperature")) {
		char *end;
		double t = strtod(val, &end);

		if (*end || t < 0 || t > 5) {
			printf("[temp is a number from 0 to 5]\n");
			return;
		}
		*c->temp = (float)t;
		printf("[temp %g%s]\n", t, t > 0 ? "" : ", greedy");
		return;
	}
	if (!strcmp(key, "top-p") || !strcmp(key, "top_p")) {
		char *end;
		double p = strtod(val, &end);

		if (*end || p <= 0 || p > 1) {
			printf("[top-p is a number above 0, at most 1]\n");
			return;
		}
		*c->top_p = (float)p;
		printf("[top-p %g%s]\n", p,
		       *c->temp > 0.0f ? "" : "; it takes effect with a temp");
		return;
	}
	if (!strcmp(key, "context") || !strcmp(key, "ctx")) {
		char *end;
		long v = strtol(val, &end, 10);
		long most = c->m->n_ctx_train ? (long)c->m->n_ctx_train : 131072;

		if (*end || v < 128 || v > most) {
			printf("[context is a number of tokens from 128 to %ld]\n",
			       most);
			return;
		}
		printf("[starting again with a %ld token context; this "
		       "conversation does not carry over]\n", v);
		restart(c, NULL, (int)v);
		return;
	}
	printf("[/set knows temp, top-p, context and system]\n");
}

void chat_setup(struct chat *c, const char *mmproj_arg)
{
	if (mmproj_arg)
		snprintf(c->mmproj, sizeof(c->mmproj), "%s", mmproj_arg);
	else if (c->path) {
		const char *s = path_sep(c->path);
		int dl = s ? (int)(s - c->path) + 1 : 0;

		snprintf(c->mmproj, sizeof(c->mmproj), "%.*smmproj-%s", dl,
			 c->path, s ? s + 1 : c->path);
	}
	c->sees = c->mmproj[0] && !access(c->mmproj, R_OK);
	scan_models(c);
}

static const struct cmd *find_cmd(const char *w, size_t n)
{
	int i;

	for (i = 0; i < NCMDS; i++)
		if (strlen(cmds[i].name) == n && !strncmp(cmds[i].name, w, n))
			return &cmds[i];
	return NULL;
}

int chat_command(struct chat *c, char *line, size_t linesz)
{
	size_t n = strcspn(line, " \n");
	const struct cmd *k = find_cmd(line, n);
	char *arg = line + n;
	char argbuf[1024];

	if (!k) {
		/* a word with nothing after it is a mistyped command; a
		 * sentence that happens to start with a slash is a message,
		 * and so is a path such as /usr/lib */
		if (line[n] == 0 && !strchr(line + 1, '/')) {
			printf("[%s is not a command; /help lists them]\n", line);
			return CHAT_DONE;
		}
		return CHAT_TEXT;
	}
	while (*arg == ' ')
		arg++;
	/* trailing blanks are not part of an argument */
	{
		size_t l = strlen(arg);

		while (l && (arg[l - 1] == ' ' || arg[l - 1] == '\n'))
			arg[--l] = 0;
	}
	snprintf(argbuf, sizeof(argbuf), "%s", arg);

	if (!strcmp(k->name, "/bye") || !strcmp(k->name, "/quit") ||
	    !strcmp(k->name, "/exit"))
		return CHAT_QUIT;
	if (!strcmp(k->name, "/help")) {
		cmd_help(c);
		return CHAT_DONE;
	}
	if (!strcmp(k->name, "/clear") || !strcmp(k->name, "/new")) {
		llama_cache_truncate(c->st, 0);
		*c->conv = 0;
		chat_log_clear(c);
		c->img_pending = 0;
		printf("[a new conversation; the model stays loaded]\n");
		return CHAT_DONE;
	}
	if (!strcmp(k->name, "/models") ||
	    (!strcmp(k->name, "/model") && !argbuf[0])) {
		list_models(c);
		return CHAT_DONE;
	}
	if (!strcmp(k->name, "/model")) {
		const char *p;

		scan_models(c);
		p = find_model(c, argbuf);
		if (!p) {
			printf("[no model called %s here; /models lists them]\n",
			       argbuf);
			return CHAT_DONE;
		}
		if (is_current(c, p)) {
			printf("[%s is the model already]\n", path_name(p));
			return CHAT_DONE;
		}
		printf("[loading %s; this conversation does not carry over]\n",
		       path_name(p));
		restart(c, p, 0);
		return CHAT_DONE;
	}
	if (!strcmp(k->name, "/retry")) {
		if (!c->last_ok || !c->last_user || c->nlog < 2) {
			printf("[nothing to answer again yet]\n");
			return CHAT_DONE;
		}
		llama_cache_truncate(c->st, c->pos0);
		*c->conv = c->conv0;
		log_pop(c);
		log_pop(c);
		c->last_ok = 0;
		if (c->last_img) {
			c->img_pending = 1;
			c->img_slash = c->last_img_slash;
		}
		if (*c->temp <= 0.0f)
			printf("[at temp 0 the same message gets the same reply; "
			       "/set temp 0.7 varies it]\n");
		snprintf(line, linesz, "%s", c->last_user);
		return CHAT_TEXT;
	}
	if (!strcmp(k->name, "/stats")) {
		cmd_stats(c);
		return CHAT_DONE;
	}
	if (!strcmp(k->name, "/details")) {
		cmd_details();
		return CHAT_DONE;
	}
	if (!strcmp(k->name, "/set")) {
		cmd_set(c, argbuf);
		return CHAT_DONE;
	}
	if (!strcmp(k->name, "/save")) {
		cmd_save(c, argbuf);
		return CHAT_DONE;
	}
	if (!strcmp(k->name, "/load")) {
		cmd_load(c, argbuf);
		return CHAT_DONE;
	}
	if (!strcmp(k->name, "/image"))
		return cmd_image(c, argbuf, line, linesz);
	return CHAT_TEXT;
}

/* ------------------------------------------------------------------ */
/* the menu                                                            */
/* ------------------------------------------------------------------ */

static int add_item(struct le_item *out, int n, int max, const char *text,
		    const char *label, const char *desc, int args)
{
	if (n >= max)
		return n;
	snprintf(out[n].text, sizeof(out[n].text), "%s", text);
	snprintf(out[n].label, sizeof(out[n].label), "%s", label);
	snprintf(out[n].desc, sizeof(out[n].desc), "%s", desc);
	out[n].args = args;
	return n + 1;
}

int chat_complete(const char *line, struct le_item *out, int max, void *ctx)
{
	struct chat *c = ctx;
	size_t n, l = strlen(line);
	int i, k = 0, pass;

	if (line[0] != '/')
		return 0;
	n = strcspn(line, " ");

	if (n == l) {                           /* the command itself */
		for (pass = 0; pass < 2 && !k; pass++)
			for (i = 0; i < NCMDS; i++) {
				char lab[96];

				if (cmds[i].alias != pass ||
				    (cmds[i].vision && !c->sees) ||
				    strncmp(cmds[i].name, line, n))
					continue;
				snprintf(lab, sizeof(lab), "%s%s%s",
					 cmds[i].name,
					 cmds[i].args[0] ? " " : "",
					 cmds[i].args);
				k = add_item(out, k, max, cmds[i].name, lab,
					     cmds[i].help, cmds[i].nargs);
			}
		return k;
	}

	if (n == 6 && !strncmp(line, "/model", 6)) {  /* a model's name */
		const char *w = line + 7;
		size_t wl = strlen(w);

		if (strchr(w, ' '))
			return 0;
		for (i = 0; i < c->nmodels; i++) {
			const char *b = path_name(c->models[i]);
			char t[300], sz[32], d[64];
			size_t bl = strlen(b);

			if (strncasecmp(b, w, wl))
				continue;
			snprintf(t, sizeof(t), "/model %.*s", (int)(bl - 5), b);
			size_note(c->models[i], sz, sizeof(sz));
			snprintf(d, sizeof(d), "%s%s", sz,
				 is_current(c, c->models[i]) ? ", this one" : "");
			k = add_item(out, k, max, t, b, d, 0);
		}
		return k;
	}

	if (n == 4 && !strncmp(line, "/set", 4)) {     /* a setting's name */
		const char *w = line + 5;

		if (strchr(w, ' '))
			return 0;
		for (i = 0; i < NKEYS; i++) {
			char t[64];

			if (strncmp(set_keys[i].key, w, strlen(w)))
				continue;
			snprintf(t, sizeof(t), "/set %s", set_keys[i].key);
			k = add_item(out, k, max, t, set_keys[i].key,
				     set_keys[i].help, 2);
		}
		return k;
	}
	return 0;
}

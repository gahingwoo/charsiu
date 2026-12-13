/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * chatcmd - the slash commands of a conversation in charsiu_run.
 *
 * charsiu_run owns the model, the cache and the turn loop; this owns the
 * conversation as text (what was said, so it can be saved, loaded and
 * answered again), the command table the menu shows, and the commands
 * themselves. Every command here does what its row in the menu says on the
 * desk; one that the engine cannot do is not in the table.
 */
#ifndef CHARSIU_CHATCMD_H
#define CHARSIU_CHATCMD_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "charsiu_llm.h"
#include "charsiu_vision.h"
#include "lineedit.h"

struct chat_msg {
	char role[16];          /* "user" or "assistant" */
	char *text;
};

struct chat {
	/* main()'s, borrowed */
	struct llama_state *st;
	const struct llama_model *m;
	int *conv;              /* turns in the cache; 0 = a new conversation */
	const char **sys;
	float *temp, *top_p;
	const char *path;
	int argc;
	char **argv;

	/* the conversation as text, in the order it reached the cache */
	struct chat_msg *log;
	int nlog, caplog;
	int replay;             /* loaded by /load, not in the cache yet */
	char *reply;            /* the reply being printed */
	size_t nreply, capreply;

	/* /retry: where the last turn started, and what it was */
	int last_ok, pos0, conv0, last_img, last_img_slash;
	int next_pos0, next_conv0;      /* the turn being built */
	char *last_user;

	/* /stats */
	int s_ok, s_prompt_tok, s_gen_tok, s_stopped;
	double s_prompt_ms, s_gen_ms;

	/* /image */
	char mmproj[1024];
	int sees;
	struct charsiu_vision *vis;
	int *have_vision;
	float **img_embd;
	unsigned *img_tok;
	int img_pending;        /* the next turn carries a picture */
	int img_slash;          /* ... and it came from /image, not --image */

	/* the menu's list of models */
	char **models;
	int nmodels;
};

enum { CHAT_TEXT = 0, CHAT_DONE = 1, CHAT_QUIT = 2 };

void chat_setup(struct chat *c, const char *mmproj_arg);

/*
 * A line that starts with '/': run it if it is a command. CHAT_TEXT means
 * send `line` to the model (it may have been rewritten, as /retry and /image
 * with a question do), CHAT_DONE read the next line, CHAT_QUIT leave.
 */
int chat_command(struct chat *c, char *line, size_t linesz);

/* the menu under the input line (an le_complete_fn) */
int chat_complete(const char *line, struct le_item *out, int max, void *ctx);

void chat_log_push(struct chat *c, const char *role, const char *text);
void chat_log_clear(struct chat *c);
void chat_reply_add(struct chat *c, const char *s, int n);

/* the logged turns in the template, for a conversation fed after /load */
size_t chat_history_need(const struct chat *c);
size_t chat_history_render(const struct chat *c, char *out, size_t max,
			   enum chat_fmt fmt);

#endif

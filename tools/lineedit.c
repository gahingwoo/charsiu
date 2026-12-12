// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

/*
 * lineedit - the input line of a conversation, with a menu under it.
 *
 * WHY NOT readline. Nothing in this tree links one, the board images do not
 * all carry it, and what a conversation needs is small: move and edit inside
 * one message, take a few lines pasted at once, walk back through what was
 * said, and show the slash commands while one is being typed. That is a few
 * hundred lines of termios and escapes.
 *
 * THE DRAWING IS ALWAYS THE WHOLE THING. Every key goes back to the first row
 * of the input, erases to the end of the screen, and draws the prompt, the
 * text and the menu again. Nothing above the prompt is ever touched, so the
 * conversation scrolls up when the menu needs the rows and is never written
 * over; erasing to the end of the screen is also what takes the menu away.
 *
 * WRAPPING IS DONE HERE, NOT BY THE TERMINAL. A character that does not fit
 * in what is left of a row starts the next one with an explicit CR LF, so the
 * rows the cursor has to climb are always the rows this code counted -- and a
 * two column CJK character at the last column wraps whole rather than being
 * cut in half by the terminal's own idea of where the edge is.
 */

#define _POSIX_C_SOURCE 200809L

#include "lineedit.h"

#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#define LE_MENU_ROWS  8
#define LE_MAX_ITEMS  64
#define LE_HIST       100

static struct termios le_orig;
static volatile sig_atomic_t le_raw;
static volatile sig_atomic_t le_winch;
static int le_signals_set;

static char *le_hist[LE_HIST];
static int le_hist_n;

/* ------------------------------------------------------------------ */
/* the terminal                                                        */
/* ------------------------------------------------------------------ */

/*
 * ALL THE WAY BACK, FROM ANYWHERE. A raw terminal left behind by a program
 * that died is a shell that no longer echoes, which looks like a hung board.
 * This runs on the way out of every read, at exit, and from the handler of
 * every signal that would end the process while the terminal is raw.
 */
void le_restore(void)
{
	if (!le_raw)
		return;
	/* bracketed paste off, cursor on; async-signal-safe calls only */
	if (write(1, "\x1b[?2004l\x1b[?25h", 14) < 0) {
		/* nothing to do about it */
	}
	tcsetattr(0, TCSADRAIN, &le_orig);
	le_raw = 0;
}

static struct sigaction le_old[4];
static const int le_sigs[4] = { SIGTERM, SIGHUP, SIGQUIT, SIGPIPE };

static void le_on_fatal(int sig)
{
	int k;

	le_restore();
	for (k = 0; k < 4; k++)
		if (le_sigs[k] == sig)
			sigaction(sig, &le_old[k], NULL);
	raise(sig);
}

static void le_on_winch(int sig)
{
	(void)sig;
	le_winch = 1;
}

static void le_install(void)
{
	struct sigaction sa;
	int k;

	if (le_signals_set)
		return;
	le_signals_set = 1;
	atexit(le_restore);
	memset(&sa, 0, sizeof(sa));
	sigemptyset(&sa.sa_mask);
	sa.sa_handler = le_on_fatal;
	for (k = 0; k < 4; k++) {
		struct sigaction cur;

		/* someone else's handler, or an ignore, stays theirs */
		sigaction(le_sigs[k], NULL, &cur);
		le_old[k] = cur;
		if (cur.sa_handler == SIG_DFL)
			sigaction(le_sigs[k], &sa, NULL);
	}
}

/*
 * SIGWINCH ONLY WHILE A LINE IS READ, AND WITH SA_RESTART. Left installed
 * without it, a resize during a reply interrupted the NPU submit ioctl,
 * which does not retry on EINTR. A resize at the prompt now redraws at
 * the next key rather than at once.
 */
static struct sigaction le_old_winch;

static void le_winch_on(void)
{
	struct sigaction sa;

	memset(&sa, 0, sizeof(sa));
	sigemptyset(&sa.sa_mask);
	sa.sa_handler = le_on_winch;
	sa.sa_flags = SA_RESTART;
	sigaction(SIGWINCH, &sa, &le_old_winch);
}

static void le_winch_off(void)
{
	sigaction(SIGWINCH, &le_old_winch, NULL);
}

static int le_enter_raw(void)
{
	struct termios t;

	if (tcgetattr(0, &le_orig) < 0)
		return -1;
	t = le_orig;
	t.c_iflag &= ~(tcflag_t)(BRKINT | ICRNL | INPCK | ISTRIP | IXON);
	t.c_cflag |= CS8;
	/*
	 * ISIG OFF: Ctrl-C at the prompt is a key, not a signal. The reply
	 * that streams afterwards runs with the terminal as it was, so Ctrl-C
	 * there still raises SIGINT and stops the reply.
	 */
	t.c_lflag &= ~(tcflag_t)(ECHO | ICANON | IEXTEN | ISIG);
	t.c_cc[VMIN] = 1;
	t.c_cc[VTIME] = 0;
	/* TCSADRAIN, not FLUSH: a line typed while the reply ran is kept */
	if (tcsetattr(0, TCSADRAIN, &t) < 0)
		return -1;
	le_raw = 1;
	return 0;
}

int le_usable(void)
{
	const char *term = getenv("TERM");
	const char *plain = getenv("CHARSIU_PLAIN");

	if (plain && *plain && strcmp(plain, "0"))
		return 0;
	if (!term || !*term || !strcmp(term, "dumb"))
		return 0;
	return isatty(0) && isatty(1);
}

static void le_size(int *cols, int *rows)
{
	struct winsize ws;

	*cols = 80;
	*rows = 24;
	if (!ioctl(1, TIOCGWINSZ, &ws)) {
		if (ws.ws_col > 0)
			*cols = ws.ws_col;
		if (ws.ws_row > 0)
			*rows = ws.ws_row;
	}
	if (*cols < 8)
		*cols = 8;
}

/* ------------------------------------------------------------------ */
/* UTF-8 and display width                                             */
/* ------------------------------------------------------------------ */

/*
 * One unit at s[i]: a whole well-formed character, or a single byte that is
 * not one (shown as '?', one column). Returns its length in bytes.
 */
static int u8_unit(const char *s, size_t n, size_t i, unsigned *cp)
{
	const unsigned char *p = (const unsigned char *)s + i;
	size_t left = n - i;
	unsigned c = p[0], v;
	int len, k;

	if (c < 0x80) {
		*cp = c;
		return 1;
	}
	if (c >= 0xc2 && c <= 0xdf) {
		len = 2;
		v = c & 0x1f;
	} else if (c >= 0xe0 && c <= 0xef) {
		len = 3;
		v = c & 0x0f;
	} else if (c >= 0xf0 && c <= 0xf4) {
		len = 4;
		v = c & 0x07;
	} else {
		*cp = 0xfffd;
		return 1;
	}
	if ((size_t)len > left) {
		*cp = 0xfffd;
		return 1;
	}
	for (k = 1; k < len; k++) {
		if ((p[k] & 0xc0) != 0x80) {
			*cp = 0xfffd;
			return 1;
		}
		v = (v << 6) | (p[k] & 0x3f);
	}
	if ((len == 3 && v < 0x800) || (len == 4 && v < 0x10000) ||
	    (v >= 0xd800 && v <= 0xdfff) || v > 0x10ffff) {
		*cp = 0xfffd;
		return 1;
	}
	*cp = v;
	return len;
}

/* the start of the unit that ends at i */
static size_t u8_prev(const char *s, size_t i)
{
	size_t j;

	if (!i)
		return 0;
	for (j = i - 1; j > 0 && i - j < 4 &&
	     ((unsigned char)s[j] & 0xc0) == 0x80; j--)
		;
	{
		unsigned cp;

		if (j + (size_t)u8_unit(s, i, j, &cp) == i)
			return j;
	}
	return i - 1;
}

/*
 * Columns a code point takes. East Asian wide and fullwidth are two, the
 * combining marks and zero width characters are none. Enough for the CJK,
 * kana, hangul and fullwidth forms a person types; not a Unicode database.
 */
static int cp_width(unsigned cp)
{
	if (cp == 0xfffd)
		return 1;
	if ((cp >= 0x0300 && cp <= 0x036f) || (cp >= 0x200b && cp <= 0x200f) ||
	    (cp >= 0xfe00 && cp <= 0xfe0f) || cp == 0x2060)
		return 0;
	if ((cp >= 0x1100 && cp <= 0x115f) || (cp >= 0x2e80 && cp <= 0x303e) ||
	    (cp >= 0x3041 && cp <= 0x33ff) || (cp >= 0x3400 && cp <= 0x4dbf) ||
	    (cp >= 0x4e00 && cp <= 0x9fff) || (cp >= 0xa000 && cp <= 0xa4cf) ||
	    (cp >= 0xac00 && cp <= 0xd7a3) || (cp >= 0xf900 && cp <= 0xfaff) ||
	    (cp >= 0xfe30 && cp <= 0xfe4f) || (cp >= 0xff00 && cp <= 0xff60) ||
	    (cp >= 0xffe0 && cp <= 0xffe6) || (cp >= 0x1f300 && cp <= 0x1f64f) ||
	    (cp >= 0x1f900 && cp <= 0x1f9ff) || (cp >= 0x20000 && cp <= 0x3fffd))
		return 2;
	return 1;
}

int le_width(const char *s, size_t n)
{
	size_t i = 0;
	int w = 0;

	while (i < n) {
		unsigned cp;

		i += (size_t)u8_unit(s, n, i, &cp);
		w += cp < 0x20 ? 1 : cp_width(cp);
	}
	return w;
}

/* ------------------------------------------------------------------ */
/* an output buffer, written once a frame                              */
/* ------------------------------------------------------------------ */

struct obuf {
	char *b;
	size_t n, cap;
};

static void ob_put(struct obuf *o, const char *s, size_t n)
{
	if (o->n + n + 1 > o->cap) {
		size_t c = o->cap ? o->cap * 2 : 4096;
		char *nb;

		while (c < o->n + n + 1)
			c *= 2;
		nb = realloc(o->b, c);
		if (!nb)
			return;
		o->b = nb;
		o->cap = c;
	}
	memcpy(o->b + o->n, s, n);
	o->n += n;
}

static void ob_str(struct obuf *o, const char *s)
{
	ob_put(o, s, strlen(s));
}

static void ob_fmt(struct obuf *o, const char *f, int v)
{
	char t[32];
	int k = snprintf(t, sizeof(t), f, v);

	if (k > 0)
		ob_put(o, t, (size_t)k);
}

static void ob_flush(struct obuf *o)
{
	size_t off = 0;

	while (off < o->n) {
		ssize_t w = write(1, o->b + off, o->n - off);

		if (w < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		off += (size_t)w;
	}
	o->n = 0;
}

/*
 * At most `cols` columns of s, cut on a character and never through a wide
 * one. Returns the columns written.
 */
static int ob_clip(struct obuf *o, const char *s, int cols)
{
	size_t n = strlen(s), i = 0;
	int w = 0;

	while (i < n) {
		unsigned cp;
		int l = u8_unit(s, n, i, &cp), cw;

		cw = cp < 0x20 ? 1 : cp_width(cp);
		if (w + cw > cols)
			break;
		if (cp < 0x20 || cp == 0xfffd)
			ob_put(o, cp == '\t' ? " " : "?", 1);
		else
			ob_put(o, s + i, (size_t)l);
		w += cw;
		i += (size_t)l;
	}
	return w;
}

/* ------------------------------------------------------------------ */
/* the editor                                                          */
/* ------------------------------------------------------------------ */

struct ed {
	char *buf;
	size_t cap, len, pos;
	const char *prompt;
	int cur_row;            /* rows from the top of the drawing to the cursor */
	le_complete_fn complete;
	void *ctx;
	struct le_item items[LE_MAX_ITEMS];
	int nitems, sel, top, dismissed;
	int hidx;               /* history index being shown, le_hist_n = none */
	char *stash;            /* the line being typed when history was entered */
	struct obuf o;
};

static int menu_open(const struct ed *e)
{
	return e->nitems > 0 && !e->dismissed;
}

static void ed_refresh_items(struct ed *e)
{
	e->nitems = 0;
	e->sel = 0;
	e->top = 0;
	if (!e->complete || memchr(e->buf, '\n', e->len))
		return;
	e->nitems = e->complete(e->buf, e->items, LE_MAX_ITEMS, e->ctx);
	if (e->nitems < 0)
		e->nitems = 0;
}

/* the line changed: the menu follows it and opens again if Esc closed it */
static void ed_changed(struct ed *e)
{
	e->dismissed = 0;
	ed_refresh_items(e);
}

/*
 * Draw everything from the first row of the input down. `menu` 0 draws the
 * line alone, which is how it is left behind once Enter is pressed.
 */
static void ed_draw(struct ed *e, int menu)
{
	struct obuf *o = &e->o;
	int cols, trows, row = 0, col, crow = -1, ccol = 0;
	size_t i = 0;

	le_size(&cols, &trows);
	ob_str(o, "\x1b[?25l");
	if (e->cur_row > 0)
		ob_fmt(o, "\x1b[%dA", e->cur_row);
	ob_str(o, "\r\x1b[J");
	col = ob_clip(o, e->prompt, cols - 1);

	for (;;) {
		unsigned cp;
		int l, w;

		if (i == e->pos) {
			crow = row;
			ccol = col;
			if (ccol >= cols) {
				crow++;
				ccol = 0;
			}
		}
		if (i >= e->len)
			break;
		l = u8_unit(e->buf, e->len, i, &cp);
		if (cp == '\n') {
			ob_str(o, "\r\n");
			row++;
			col = ob_clip(o, "  ", cols - 1);
			i += (size_t)l;
			continue;
		}
		w = cp < 0x20 ? 1 : cp_width(cp);
		if (col + w > cols) {
			ob_str(o, "\r\n");
			row++;
			col = 0;
			if (i == e->pos) {
				crow = row;
				ccol = 0;
			}
		}
		if (cp < 0x20 || cp == 0xfffd)
			ob_put(o, cp == '\t' ? " " : "?", 1);
		else
			ob_put(o, e->buf + i, (size_t)l);
		col += w;
		i += (size_t)l;
	}
	/* a full last row: put the terminal on the next one, where we think
	 * the cursor is, rather than in the pending-wrap column */
	if (col >= cols) {
		ob_str(o, "\r\n");
		row++;
		col = 0;
	}

	if (menu && menu_open(e)) {
		int vis = LE_MENU_ROWS, k, labw = 0;

		if (vis > trows - 2)
			vis = trows - 2;
		if (vis < 1)
			vis = 1;
		if (vis > e->nitems)
			vis = e->nitems;
		if (e->sel < e->top)
			e->top = e->sel;
		if (e->sel >= e->top + vis)
			e->top = e->sel - vis + 1;
		for (k = 0; k < e->nitems; k++) {
			int w = le_width(e->items[k].label,
					 strlen(e->items[k].label));

			if (w > labw)
				labw = w;
		}
		if (labw > cols / 2)
			labw = cols / 2;
		for (k = e->top; k < e->top + vis; k++) {
			const struct le_item *it = &e->items[k];
			int left = cols - 1, w;

			ob_str(o, "\r\n");
			row++;
			if (k == e->sel)
				ob_str(o, "\x1b[7m");
			w = ob_clip(o, k == e->sel ? "> " : "  ", left);
			left -= w;
			w = ob_clip(o, it->label, left < labw ? left : labw);
			left -= w;
			/* the description only where there is room for some */
			if (it->desc[0] && left >= 12) {
				int pad = labw - w + 2;

				while (pad-- > 0 && left > 0) {
					ob_put(o, " ", 1);
					left--;
				}
				if (k != e->sel)
					ob_str(o, "\x1b[2m");
				ob_clip(o, it->desc, left);
			}
			ob_str(o, "\x1b[0m");
		}
	}

	if (crow < 0) {
		crow = row;
		ccol = col;
	}
	if (row > crow)
		ob_fmt(o, "\x1b[%dA", row - crow);
	ob_str(o, "\r");
	if (ccol > 0)
		ob_fmt(o, "\x1b[%dC", ccol);
	ob_str(o, "\x1b[?25h");
	e->cur_row = crow;
	ob_flush(o);
}

static int ed_insert(struct ed *e, const char *s, size_t n)
{
	if (e->len + n + 1 > e->cap)
		return -1;
	memmove(e->buf + e->pos + n, e->buf + e->pos, e->len - e->pos);
	memcpy(e->buf + e->pos, s, n);
	e->len += n;
	e->pos += n;
	e->buf[e->len] = 0;
	return 0;
}

static void ed_delete(struct ed *e, size_t from, size_t to)
{
	if (to <= from)
		return;
	memmove(e->buf + from, e->buf + to, e->len - to);
	e->len -= to - from;
	if (e->pos > to)
		e->pos -= to - from;
	else if (e->pos > from)
		e->pos = from;
	e->buf[e->len] = 0;
}

static void ed_set(struct ed *e, const char *s)
{
	size_t n = strlen(s);

	if (n >= e->cap)
		n = e->cap - 1;
	/* never leave half a character at the cut */
	while (n > 0 && ((unsigned char)s[n] & 0xc0) == 0x80)
		n--;
	memcpy(e->buf, s, n);
	e->buf[n] = 0;
	e->len = e->pos = n;
}

static void ed_history(struct ed *e, int dir)
{
	int to = e->hidx + dir;

	if (to < 0 || to > le_hist_n)
		return;
	if (e->hidx == le_hist_n) {
		free(e->stash);
		e->stash = strdup(e->buf);
	}
	e->hidx = to;
	ed_set(e, to == le_hist_n ? (e->stash ? e->stash : "") : le_hist[to]);
	/* a line out of history is not being typed: no menu over it */
	ed_refresh_items(e);
	e->dismissed = 1;
}

/* a byte, or -1 when nothing arrives within ms (ms < 0 waits forever) */
static int le_back = -1;   /* one byte read too far, given back */

static int rd(int ms)
{
	unsigned char c;

	if (le_back >= 0) {
		int b = le_back;

		le_back = -1;
		return b;
	}
	for (;;) {
		ssize_t r;

		if (ms >= 0) {
			struct pollfd p = { 0, POLLIN, 0 };
			int k = poll(&p, 1, ms);

			if (k < 0 && errno == EINTR)
				continue;
			if (k <= 0)
				return -1;
		}
		r = read(0, &c, 1);
		if (r == 1)
			return c;
		if (r < 0 && errno == EINTR) {
			if (le_winch)
				return -3;
			continue;
		}
		return -2;   /* closed */
	}
}

static int pending(void)
{
	struct pollfd p = { 0, POLLIN, 0 };

	if (le_back >= 0)
		return 1;

	return poll(&p, 1, 0) > 0;
}

/*
 * The whole character that starts with byte c, into u: its length, or 0
 * when it is not one. A byte that breaks the sequence is GIVEN BACK, not
 * eaten: it may be the ESC that ends a paste, or the Enter after a stray
 * lead byte. Nothing partial is ever returned, so nothing partial is
 * ever inserted.
 */
static int read_char(int c, char *u)
{
	int need = c < 0x80 ? 1 : c >= 0xf5 ? 0 : c >= 0xf0 ? 4 :
		   c >= 0xe0 ? 3 : c >= 0xc2 ? 2 : 0, k;

	u[0] = (char)c;
	for (k = 1; k < need; k++) {
		int d = rd(100);

		if (d < 0x80 || d > 0xbf) {
			if (d >= 0)
				le_back = d;
			return 0;
		}
		u[k] = (char)d;
	}
	return need;
}

enum { K_NONE = 0x100, K_UP, K_DOWN, K_LEFT, K_RIGHT, K_HOME, K_END,
       K_DEL, K_ESC, K_PASTE_ON, K_PASTE_OFF, K_WINCH, K_CLOSED };

/* the rest of an escape sequence; ESC has been read */
static int read_escape(void)
{
	int c = rd(50), d, n = 0;

	if (c < 0)
		return K_ESC;
	if (c == 'O') {
		d = rd(50);
		return d == 'H' ? K_HOME : d == 'F' ? K_END : d == 'A' ? K_UP :
		       d == 'B' ? K_DOWN : d == 'C' ? K_RIGHT :
		       d == 'D' ? K_LEFT : K_NONE;
	}
	if (c != '[')
		return K_NONE;   /* Alt-something: nothing here uses it */
	for (;;) {
		d = rd(50);
		if (d < 0)
			return K_NONE;
		if (d >= '0' && d <= '9') {
			if (n < 100000)         /* bounded: no key needs more */
				n = n * 10 + (d - '0');
			continue;
		}
		if (d == ';') {     /* modifiers: keep the key, drop the rest */
			n = n ? n : 1;
			while ((d = rd(50)) >= '0' && d <= '9')
				;
			if (d < 0)
				return K_NONE;
			if (d != '~')
				goto final;
			goto tilde;
		}
		if (d == '~')
			goto tilde;
final:
		switch (d) {
		case 'A': return K_UP;
		case 'B': return K_DOWN;
		case 'C': return K_RIGHT;
		case 'D': return K_LEFT;
		case 'H': return K_HOME;
		case 'F': return K_END;
		default:  return K_NONE;
		}
	}
tilde:
	switch (n) {
	case 1: case 7: return K_HOME;
	case 4: case 8: return K_END;
	case 3: return K_DEL;
	case 200: return K_PASTE_ON;
	case 201: return K_PASTE_OFF;
	default: return K_NONE;
	}
}

/* take the highlighted row: 1 when the line is finished and should run */
static int ed_take(struct ed *e, int enter)
{
	const struct le_item *it = &e->items[e->sel];
	char t[sizeof(it->text) + 2];
	size_t n = strlen(e->buf);

	/* the line already reads this row, give or take trailing blanks */
	while (n && e->buf[n - 1] == ' ')
		n--;
	if (enter && it->args != 2 && n == strlen(it->text) &&
	    !strncmp(e->buf, it->text, n)) {
		e->buf[n] = 0;
		e->len = e->pos = n;
		return 1;
	}
	snprintf(t, sizeof(t), "%s%s", it->text,
		 it->args && !enter ? " " : it->args == 2 ? " " : "");
	ed_set(e, t);
	ed_changed(e);
	return 0;
}

int le_readline(const char *prompt, char *out, size_t outsz,
		le_complete_fn complete, void *ctx)
{
	struct ed e;
	int paste = 0, ret = 0;

	if (!outsz)
		return LE_EOF;
	fflush(stdout);
	le_install();
	if (le_enter_raw() < 0) {
		/* not a terminal after all: read it the plain way */
		if (!fgets(out, (int)outsz, stdin))
			return LE_EOF;
		out[strcspn(out, "\n")] = 0;
		return (int)strlen(out);
	}

	le_winch_on();
	memset(&e, 0, sizeof(e));
	e.buf = out;
	e.cap = outsz;
	e.buf[0] = 0;
	e.prompt = prompt;
	e.complete = complete;
	e.ctx = ctx;
	e.hidx = le_hist_n;
	{
		static const char bp[] = "\x1b[?2004h";

		ob_put(&e.o, bp, sizeof(bp) - 1);
	}
	ed_draw(&e, 1);

	for (;;) {
		int c = rd(-1), done = 0;

		if (c == -3) {
			le_winch = 0;
			ed_draw(&e, 1);
			continue;
		}
		if (c == -2) {
			ret = e.len ? (int)e.len : LE_EOF;
			break;
		}
		if (c == 27)
			c = read_escape();

		if (c == K_PASTE_ON) {
			paste = 1;
			continue;
		}
		if (c == K_PASTE_OFF) {
			paste = 0;
			ed_changed(&e);
			ed_draw(&e, 1);
			continue;
		}
		if (paste) {
			/* everything pasted is text, a newline included */
			if (c == '\r' || c == '\n' || c == '\t')
				ed_insert(&e, c == '\t' ? "\t" : "\n", 1);
			else if (c >= 0x20 && c < 0x100) {
				char u[4];
				int k = read_char(c, u);

				if (k)
					ed_insert(&e, u, (size_t)k);
			}
			/* a long paste draws once, at the end */
			if (!pending())
				ed_draw(&e, 0);
			continue;
		}

		switch (c) {
		case '\r':
		case '\n':
			if (menu_open(&e)) {
				if (ed_take(&e, 1))
					done = 1;
				break;
			}
			/*
			 * MORE INPUT ALREADY WAITING behind a newline is a
			 * paste from a terminal without bracketed paste: keep
			 * it as one message rather than sending each line.
			 */
			if (pending()) {
				ed_insert(&e, "\n", 1);
				break;
			}
			done = 1;
			break;
		case '\t':
			if (menu_open(&e))
				ed_take(&e, 0);
			break;
		case K_ESC:
			e.dismissed = 1;
			break;
		case K_UP:
		case 16:          /* Ctrl-P */
			if (menu_open(&e))
				e.sel = (e.sel + e.nitems - 1) % e.nitems;
			else
				ed_history(&e, -1);
			break;
		case K_DOWN:
		case 14:          /* Ctrl-N */
			if (menu_open(&e))
				e.sel = (e.sel + 1) % e.nitems;
			else
				ed_history(&e, 1);
			break;
		case K_LEFT:
		case 2:           /* Ctrl-B */
			e.pos = u8_prev(e.buf, e.pos);
			break;
		case K_RIGHT:
		case 6: {         /* Ctrl-F */
			unsigned cp;

			if (e.pos < e.len)
				e.pos += (size_t)u8_unit(e.buf, e.len, e.pos,
							 &cp);
			break;
		}
		case K_HOME:
		case 1:           /* Ctrl-A */
			e.pos = 0;
			break;
		case K_END:
		case 5:           /* Ctrl-E */
			e.pos = e.len;
			break;
		case 127:
		case 8:           /* Backspace */
			if (e.pos) {
				ed_delete(&e, u8_prev(e.buf, e.pos), e.pos);
				ed_changed(&e);
			}
			break;
		case K_DEL:
			if (e.pos < e.len) {
				unsigned cp;

				ed_delete(&e, e.pos, e.pos + (size_t)u8_unit(
					  e.buf, e.len, e.pos, &cp));
				ed_changed(&e);
			}
			break;
		case 4:           /* Ctrl-D */
			if (!e.len) {
				ret = LE_EOF;
				done = 2;
			} else if (e.pos < e.len) {
				unsigned cp;

				ed_delete(&e, e.pos, e.pos + (size_t)u8_unit(
					  e.buf, e.len, e.pos, &cp));
				ed_changed(&e);
			}
			break;
		case 3:           /* Ctrl-C */
			/* a line being typed is cleared; an empty one leaves */
			if (!e.len) {
				ret = LE_INTERRUPT;
				done = 2;
			} else {
				ed_set(&e, "");
				e.hidx = le_hist_n;
				ed_changed(&e);
			}
			break;
		case 21:          /* Ctrl-U */
			ed_delete(&e, 0, e.pos);
			ed_changed(&e);
			break;
		case 11:          /* Ctrl-K */
			ed_delete(&e, e.pos, e.len);
			ed_changed(&e);
			break;
		case 23: {        /* Ctrl-W */
			size_t p = e.pos;

			while (p && (e.buf[p - 1] == ' ' || e.buf[p - 1] == '\n'))
				p--;
			while (p && e.buf[p - 1] != ' ' && e.buf[p - 1] != '\n')
				p = u8_prev(e.buf, p);
			ed_delete(&e, p, e.pos);
			ed_changed(&e);
			break;
		}
		case 12:          /* Ctrl-L */
			ob_str(&e.o, "\x1b[H\x1b[2J");
			e.cur_row = 0;
			break;
		default:
			if (c >= 0x20 && c < 0x100 && c != 0x7f) {
				char u[4];
				int k = read_char(c, u);

				if (!k)
					break;   /* a broken sequence: dropped */
				if (!ed_insert(&e, u, (size_t)k))
					ed_changed(&e);
				else if (write(1, "\a", 1) < 0) {
					/* full; the bell says so */
				}
			}
			break;
		}
		if (done == 2) {
			e.nitems = 0;
			e.pos = e.len;
			ed_draw(&e, 0);
			break;
		}
		if (done) {
			e.nitems = 0;
			e.pos = e.len;
			ed_draw(&e, 0);
			ret = (int)e.len;
			break;
		}
		/* a typed-ahead run of keys draws once, at the end of it */
		if (!pending())
			ed_draw(&e, 1);
	}
	ob_str(&e.o, "\r\n");
	ob_flush(&e.o);
	free(e.o.b);
	free(e.stash);
	le_restore();
	le_winch_off();
	return ret;
}

void le_history_add(const char *line)
{
	if (!line || !*line)
		return;
	if (le_hist_n && !strcmp(le_hist[le_hist_n - 1], line))
		return;
	if (le_hist_n == LE_HIST) {
		free(le_hist[0]);
		memmove(le_hist, le_hist + 1, (LE_HIST - 1) * sizeof(*le_hist));
		le_hist_n--;
	}
	le_hist[le_hist_n] = strdup(line);
	if (le_hist[le_hist_n])
		le_hist_n++;
}

// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */

#define _POSIX_C_SOURCE 200809L     /* clock_gettime, for the split's stats */

/*
 * The NPU's number format, computed on the CPU.
 *
 * Step 2 of the plan moves a projection onto the NPU. Before any of that is
 * worth writing, one question has to be answered and it can be answered here:
 * does the format the hardware imposes -- signed int8 weights with one scale
 * per output channel, against an activation with ONE scale for the whole
 * vector -- cost the model its output?
 *
 * The CPU decode loop is the oracle, so the way to ask is to run the whole
 * model in exactly that format and compare the tokens.
 *
 * It is deliberately NOT fast. It holds a second copy of every routed tensor in
 * int8 and does a plain widening dot. What it produces is an accuracy answer
 * and the exact buffers a converter will later write to a file: q, scale, and
 * the per channel weight sum the coefficient buffer needs.
 */

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <time.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "charsiu.h"
#include "charsiu_llm.h"

#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
#include <arm_neon.h>
#endif


/*
 * FOUR BITS IN MEMORY, NOT EIGHT: WHAT t->q HOLDS, AND WHY THAT IS ONE BOOL.
 *
 * t->q used to keep one whole int8_t per int4 code, which is a second copy of
 * every routed weight at DOUBLE the width of the gguf it was read from and
 * double the width the hardware is handed. Counted over the tensors llama.c
 * actually routes, on the real files: Qwen3-0.6B is 595 984 384 codes, so q was
 * 596.0 MB of it; gemma-3-1b is 999.8 MB and Phi-3.5-mini 3722.4 MB. That is
 * the largest single line in this runtime's memory and more than half of it,
 * on a board with 8 GB shared with everything else -- the 1068 MB Qwen3 peak
 * npudev's output buffer note weighs against Rockchip's 513 has all 596 of
 * these MB inside it.
 *
 * Packed, and measured on the development host, which routes every one of those
 * tensors through the CPU fallback because it has no NPU:
 *
 *   Qwen3-0.6B     953 -> 669 MiB     -284    -29.8%
 *   gemma-3-1b    1682 -> 1205 MiB    -477    -28.4%
 *   Phi-3.5-mini  5679 -> 3904 MiB   -1775    -31.3%
 *
 * with the generated text of all three byte identical to the same binary built
 * before the change, and the decode rate unchanged on the two small ones.
 *
 * So a row of q is packed two codes to a byte, LOW NIBBLE FIRST: column i of a
 * row lives in the low half of byte i/2 when i is even and the high half when i
 * is odd. That is exactly the layout npudev's e->cq already uses for the CPU's
 * share of a split projection, nibble order included -- which is why that copy
 * is now a memcpy of the row instead of a gather.
 *
 * ROW STRIDED, ((k + 1) / 2) BYTES A ROW, and NOT the flat (n*k + 1)/2 the
 * weight cache file used to hold. Three reasons, and the third is not a
 * preference:
 *
 *   - every reader of q is a ROW reader, and a byte aligned row start means the
 *     column index alone decides which half of the byte a code is in. Flat
 *     packing puts row r at nibble r*k, so at an odd k the parity alternates
 *     from row to row and every reader needs a starts-odd case. cpu_rows in
 *     npudev records what that costs when it is missed: "at k = 34 with groups
 *     of 17 the test measured 2.26 relative against 1e-6 elsewhere".
 *   - it makes e->cq a memcpy rather than a gather and a shift.
 *   - quant_rows RUNS ON THE THREAD POOL, SPLIT BY ROWS. Under flat packing
 *     at an odd k the last code of row r and the first code of row r+1 share a
 *     byte, so two workers read-modify-write the same address and one of the
 *     two nibbles is lost -- silently, and only for the shapes nobody has.
 *     Row striding makes that byte impossible: no two rows ever meet.
 *
 * The cost is one padding nibble a row at odd k: 65 nibbles across the 24
 * shapes the layout was checked at, and EXACTLY ZERO for every real model,
 * whose k is a multiple of 32 because that is gguf's own block. Which is also
 * why the weight cache file did not change length for any model that has one.
 *
 * AND IT IS A PROCESS WIDE CONSTANT, DELIBERATELY NARROWER THAN bits == 4.
 *
 * npu_tensor_build picks four bits per TENSOR: CHARSIU_NPU_W4_ONLY narrows int4
 * to the tensors whose name contains a substring. npudev has to read q back and
 * all it holds of a tensor's identity is t->name, an 80 byte copy that a long
 * enough name truncates -- so under W4_ONLY the two files could disagree about
 * the width of the same buffer, and a reader that is one nibble out of step
 * with the writer does not fail. It answers, in fluent sentences. This project
 * has shipped one fast wrong answer already and it cost four commits.
 *
 * So W4_ONLY, which is a diagnostic for WHERE the error lives rather than
 * anything a deployment runs, keeps the old one byte a code array and gives up
 * the saving. Every other int4 run -- which is every real one -- packs, and
 * "is q packed" is then a single bool that both files read from this one
 * function and that nothing per tensor can make disagree.
 */
/*
 * AN EMPTY OR ZERO VALUE MEANS OFF, AND HERE IT DID NOT.
 *
 * npudev.c fixed exactly this for the device side and wrote down what it
 * cost: `!= NULL` makes CHARSIU_NPU_W4V= turn int4 ON, there is no way to get
 * int8 past a runner that sets the variable itself, and a board round meant
 * to measure the int8 batched path ran int4 instead -- caught only because it
 * said so in its own report.
 *
 * The quantiser was left on the presence rule, so the two files disagreed
 * about the same variable: CHARSIU_NPU_W4V=0 opened an INT8 device and built
 * INT4 codes for it. Both sides read it the same way now, which is what
 * npu_mode() and act_set() in this tree already do.
 */
static int w4_env(void)
{
	const char *a = getenv("CHARSIU_NPU_W4");
	const char *b = getenv("CHARSIU_NPU_W4V");

	return (a && *a && *a != '0') || (b && *b && *b != '0');
}

/*
 * "0-2", or "4", or a comma list of those ("1,3-4,27"): is this tensor's
 * block inside one of the ranges?
 *
 * UNSET OR EMPTY MEANS NO, NOT YES. Two knobs read this and both would be
 * dangerous if an unparseable range quietly meant "everything": one of them
 * decides a tensor's WIDTH. A list item that does not parse ends the list
 * there, so it can only ever select fewer layers, never more.
 *
 * A tensor with no "blk.<n>." in its name is not a layer and is never in range.
 */
static int layer_in_range(const char *spec, const char *name)
{
	const char *b = name ? strstr(name, "blk.") : NULL;
	const char *p = spec;
	char *end;
	long lo, hi, ln;

	if (!spec || !*spec || !b)
		return 0;
	ln = strtol(b + 4, NULL, 10);
	for (;;) {
		lo = strtol(p, &end, 10);
		if (end == p)
			return 0;
		hi = lo;
		if (*end == '-') {
			p = end + 1;
			hi = strtol(p, &end, 10);
			if (end == p)
				return 0;
		}
		if (ln >= lo && ln <= hi)
			return 1;
		if (*end != ',')
			return 0;
		p = end + 1;
	}
}

/*
 * CHARSIU_NPU_INT8_LAYERS, the whole spec: a comma list of items, each a
 * block range with an optional ":name+name" that narrows that item to the
 * tensors whose name contains one of those substrings.
 *
 *   "0-1"                      every tensor of blocks 0 and 1, as always
 *   "0-6:ffn_down,14-27:attn"  down in 0-6, all four attention matrices in
 *                              14-27
 *
 * Without a ':' anywhere this is exactly layer_in_range's answer, so every
 * spec written before it means what it meant. An item that does not parse
 * ends the list there: it can only select fewer tensors, never more.
 */
static int int8_spec_match(const char *spec, const char *name)
{
	const char *b = name ? strstr(name, "blk.") : NULL;
	const char *p = spec;
	char *end;
	long lo, hi, ln;

	if (!spec || !*spec || !b)
		return 0;
	ln = strtol(b + 4, NULL, 10);
	for (;;) {
		int in;

		lo = strtol(p, &end, 10);
		if (end == p)
			return 0;
		hi = lo;
		if (*end == '-') {
			p = end + 1;
			hi = strtol(p, &end, 10);
			if (end == p)
				return 0;
		}
		in = ln >= lo && ln <= hi;
		p = end;
		if (*p == ':') {
			int hit = 0;

			p++;
			while (*p && *p != ',') {
				size_t n = strcspn(p, "+,");
				char buf[64];

				if (n > 0 && n < sizeof(buf)) {
					memcpy(buf, p, n);
					buf[n] = 0;
					if (strstr(name, buf))
						hit = 1;
				}
				p += n;
				if (*p == '+')
					p++;
			}
			in = in && hit;
		}
		if (in)
			return 1;
		if (*p != ',')
			return 0;
		p++;
	}
}

/*
 * CHARSIU_NPU_INT8_ONLY narrows CHARSIU_NPU_INT8_LAYERS to the tensors whose
 * name contains one of a comma list of substrings ("attn_v,ffn_down"), so a
 * budget can be spent on projections rather than on whole blocks. Unset or
 * empty: every tensor in range, which is what INT8_LAYERS always meant.
 */
static int name_in_list(const char *list, const char *name)
{
	const char *p = list;

	if (!list || !*list)
		return 1;
	while (*p) {
		const char *c = strchr(p, ',');
		size_t n = c ? (size_t)(c - p) : strlen(p);
		char buf[64];

		if (n > 0 && n < sizeof(buf)) {
			memcpy(buf, p, n);
			buf[n] = 0;
			if (strstr(name, buf))
				return 1;
		}
		if (!c)
			break;
		p = c + 1;
	}
	return 0;
}

int npu_q_packed(void)
{
	static int v = -1;

	if (v < 0)
		v = w4_env() && !getenv("CHARSIU_NPU_W4_ONLY");
	return v;
}

/* bytes one row of q occupies, which is what every reader of it strides by */
size_t npu_q_stride(uint64_t k)
{
	return npu_q_packed() ? (size_t)((k + 1) / 2) : (size_t)k;
}

/*
 * THE SAME QUESTION, ASKED OF ONE TENSOR.
 *
 * npu_q_packed is a process-wide answer and that is what made a mixed model
 * unaffordable: CHARSIU_NPU_W4_ONLY turned packing off for EVERY tensor, so a
 * model with eight bits on two layers paid a byte a code on the other fourteen
 * as well -- 1.0 bytes a weight, which is what all int8 costs anyway.
 *
 * The width belongs to the tensor. Both files read t->packed and neither can
 * be a nibble out of step with the other, which is the hazard the note above
 * npu_q_packed describes.
 */
size_t npu_q_stride_t(const struct npu_tensor *t)
{
	return t->packed ? (size_t)((t->k + 1) / 2) : (size_t)t->k;
}

/*
 * ONE CODE OUT OF A ROW OF q, BY COLUMN.
 *
 * pk is npu_q_packed() hoisted out of the caller's loop. It is constant for the
 * life of the process, and these sit in loops that run once per weight in the
 * model -- 1.24 billion times on Llama-3.2-1B, which is the count that made
 * getenv inside a loop worth two rounds of staging time to find.
 */
static inline int q_at(const int8_t *row, uint64_t i, int pk)
{
	unsigned v;

	if (!pk)
		return row[i];
	v = (unsigned)(uint8_t)row[i >> 1];
	v = (i & 1) ? (v >> 4) : (v & 0xfu);
	return v >= 8 ? (int)v - 16 : (int)v;
}

/*
 * EVEN COLUMNS ASSIGN, ODD COLUMNS OR, and that is what leaves a row fully
 * defined after ONE ascending pass over its columns. q is malloc'd and not
 * calloc'd, so a read-modify-write on the even half would be reading
 * uninitialised memory, and at an odd k it would also leave the row's trailing
 * padding nibble undefined for the weight cache to write out to a file.
 *
 * Every writer here does walk a row's columns in ascending order and cover all
 * of [0, k): quant_rows goes group by group and the offline weight file is read
 * a row at a time. A writer that did neither would have to clear the row first.
 */
static inline void q_put(int8_t *row, uint64_t i, int v, int pk)
{
	if (!pk)
		row[i] = (int8_t)v;
	else if (i & 1)
		row[i >> 1] = (int8_t)((unsigned)(uint8_t)row[i >> 1]
				       | (((unsigned)v & 0xfu) << 4));
	else
		row[i >> 1] = (int8_t)((unsigned)v & 0xfu);
}

/*
 * THE WEIGHT CACHE: slow once, fast after, and the user converts nothing.
 *
 * charsiu dequantises 1.24 billion Q8_0 weights to float and re-quantises them
 * at EVERY start, which measured 10 s of pure CPU on the board after round
 * 356's one pass fix and buys nothing the second time. The vendor is fast for
 * exactly one reason: a .rkllm holds weights that are already quantised, so
 * their runtime mmaps and DMAs. This does the same thing for a gguf without
 * asking anyone to convert a model -- the first run writes a sidecar and every
 * run after it reads one.
 *
 * On the SSD this is meant for, 620 MB reads in about a second against 10 s of
 * quantising. On the test SD card it is closer to a wash, which is why round
 * 356 measures the card as well.
 *
 * IT MUST NEVER SILENTLY DISAGREE WITH THE CODE. The header carries a format
 * version, the quantiser's own version, the bit width, the group size and a
 * stamp of the model file, and every record re-checks n, k and the group count.
 * Anything that does not match rebuilds from scratch rather than being patched
 * up: a cache that is subtly wrong is worse than no cache, because the failure
 * shows up as a slightly wrong sentence rather than as an error.
 *
 * THE RECORD IS A STRAIGHT COPY OF q, which is what it was not. It used to
 * pack the nibbles on the way out and unpack them on the way back in, because
 * q was one byte a code in memory and half that in the file; now that q is
 * packed itself the record is an fwrite and the read is an fread. That is the
 * whole point of the cache getting cheaper rather than only smaller:
 * gemma-3-1b's 999 751 680 codes came back in 710 to 1054 ms of staging when
 * every one of them had to be widened on the way in, and in 85 to 93 ms now.
 *
 * WHICH MEANS THE WIDTH IS PART OF THE KEY. A cache written when q was one
 * byte a code cannot be read by a build that packs it -- at an odd k the two
 * are not even the same length -- so npu_q_packed() goes into the group word
 * below. int8 caches are untouched by any of this and stay valid.
 */
/* one getenv, cached: this is asked inside loops over the whole tensor */
static int midrise_grid(void)
{
	static int v = -1;

	if (v < 0)
		v = charsiu_env_flag("CHARSIU_NPU_W4_MIDRISE", 0);
	return v;
}

#define WCACHE_MAGIC  0x43535743u        /* "CSWC" */
/*
 * 1 -> 2 on 2026-12-13: every record carries the byte count of its codes, so
 * a model that mixes widths (CHARSIU_NPU_INT8_LAYERS) can be cached: an int8
 * record read where an int4 tensor is being built has a different count and
 * stops the cache like any other out of step record. The width spec itself is
 * in the stamp (wcache_variant). Old files fail the header and are rebuilt.
 */
#define WCACHE_FORMAT 2u
/* BUMP THIS whenever the quantiser's arithmetic changes, or an old cache
 * will quietly feed the new code the old numbers.
 *
 * 2 -> 3 on 2026-09-08: int8 now writes one scale a row where it used to write
 * CHARSIU_NPU_W4_GROUP of them. `group` is in the key, but wcache_setup runs
 * once on the FIRST tensor and int8's group is now that tensor's k -- so on a
 * model whose first staged tensor is 1024 wide, which qwen3's n_embd is, the
 * new key and an old int8 key are the same number and the old file would have
 * been accepted. That is exactly the layout disagreement this week was spent
 * closing, coming back through the cache. */
#define WCACHE_QUANT  3u

struct wcache_head {
	uint32_t magic, format, quant, bits;
	uint64_t group;
	char stamp[64];
};

static struct {
	FILE *f;
	/*
	 * READING IS A MAPPING, NOT A STREAM. A record's codes are handed to
	 * the tensor as a pointer into the mapping (t->q_mapped), so a page is
	 * read off the disk only if something reads those codes. When the
	 * device's packed cache (npudev.c) serves every slice of a tensor,
	 * nothing does, and the codes cost nothing at all. r514: the 1.7B's
	 * warm quantise was still 1.8 s of fread into fresh memory.
	 */
	unsigned char *map;
	size_t size, off;
	struct wcache_head head;   /* what this run matched or wrote */
	char tmp[600], final[512]; /* writing: the temporary name, the real one */
	int writing;
	int checked;
	char path[512];
	char stamp[64];
	int overridden;
} wc;

/*
 * THE CACHE IS ONE SEQUENTIAL FILE AND ONE STATIC HANDLE. Records go in in
 * the order the tensors are built and come back in the same order, so two
 * graphs staging into it at once would interleave and neither could read the
 * result. That was fine while the language model was the only thing that
 * staged; a vision tower or a whisper encoder in the same process is a second
 * stream.
 *
 * So a caller can claim the cache for its own stretch of staging. It closes
 * whatever was open, which is what makes the previous owner's file complete.
 */
/*
 * A CACHE FILE IS NEVER REWRITTEN IN PLACE. Another process may have it
 * mapped (the reader hands out pointers into the mapping), and truncating or
 * overwriting a mapped file kills that process with SIGBUS the next time it
 * touches a page past the new end. So a cache is written under a temporary
 * name in the same directory and renamed over the real one when it is done:
 * a reader keeps the old inode, which stays valid until it unmaps it. The
 * only other operation on a cache file anywhere is unlink, which is just as
 * safe. tests/wcache_remap.c holds a mapping across a rewrite by another
 * process and reads every page.
 *
 * Done means: the owner hands the cache back (charsiu_wcache_use), or the
 * process exits. The file is a run of whole records either way; a later
 * reader that runs off its end unlinks it so the next start writes it whole.
 */
static void wcache_commit(void)
{
	if (!wc.f)
		return;
	if (fclose(wc.f) == 0 && wc.writing) {
		if (rename(wc.tmp, wc.final))
			remove(wc.tmp);
	} else if (wc.writing) {
		remove(wc.tmp);
	}
	wc.f = NULL;
	wc.writing = 0;
}

static void wcache_atexit(void)
{
	wcache_commit();
}

/* the file a reader found wanting: unlinked, never truncated */
static void wcache_unlink_current(void)
{
	const char *cp = wc.overridden ? wc.path : getenv("CHARSIU_NPU_CACHE");

	if (cp && *cp)
		remove(cp);
}

void charsiu_wcache_use(const char *path, const char *stamp)
{
	wcache_commit();
	wc.map = NULL;
	wc.writing = 0;
	wc.checked = 0;
	wc.overridden = path != NULL;
	snprintf(wc.path, sizeof(wc.path), "%s", path ? path : "");
	snprintf(wc.stamp, sizeof(wc.stamp), "%s", stamp ? stamp : "");
}

/*
 * WHAT ELSE DECIDES THE WEIGHTS, AS A HASH IN THE STAMP.
 *
 * The header's stamp names the model (its size and mtime, from the caller).
 * Two things beyond the model can now change the codes and scales without
 * changing anything else the header holds:
 *
 *   CHARSIU_NPU_W4_ACLIP   the statistics file -- hashed WHOLE, it is a few
 *                          MB -- and every setting the search reads (_MEAN,
 *                          _N, _STEP, _LS), as resolved here, plus
 *                          ACLIP_VERSION for the search's own arithmetic.
 *   CHARSIU_W4_FILE        a v2 sidecar: its size, its first and its last
 *                          MiB. A whole hash would read the 0.6 to 1.7 GB
 *                          the cache exists to avoid reading; the first MiB
 *                          carries the header text that names what the file
 *                          was made from and the first tensor's codes.
 *
 * fnv1a 64 over all of it, appended to the stamp as "|v<16 hex>". With
 * neither on nothing is appended, so every cache written before this still
 * matches.
 */
#define ACLIP_VERSION 1u
static unsigned wcache_hits;

unsigned npu_wcache_hits(void)
{
	return wcache_hits;
}

/*
 * What the code cache is doing, for npudev's packed cache, which may only
 * be read when this one is (its codes are what the packed bytes came from)
 * and must be rewritten whenever this one is: 1 reading, 2 writing, 0 off,
 * not decided yet, or abandoned (out of step).
 */
int npu_wcache_state(void)
{
	if (!wc.f)
		return 0;
	return wc.writing ? 2 : 1;
}

/*
 * The packed cache serves every slice, so nothing reads the codes in the
 * mapping: tell the kernel not to read ahead around the few pages that are
 * read (record headers, scales). Without this a fault on a header pulled in
 * the codes beside it.
 */
void npu_wcache_advise_random(void)
{
	if (wc.map && wc.size)
		posix_madvise(wc.map, wc.size, POSIX_MADV_RANDOM);
}

/*
 * The code cache's header, the identity of the codes it holds (model stamp,
 * variant, width, group). Valid while npu_wcache_state() is not 0.
 */
const void *npu_wcache_ident(size_t *len)
{
	*len = sizeof(wc.head);
	return &wc.head;
}

static uint64_t fnv_bytes(uint64_t h, const void *p, size_t n)
{
	const unsigned char *b = p;

	for (size_t i = 0; i < n; i++)
		h = (h ^ b[i]) * 1099511628211ull;
	return h;
}

static uint64_t fnv_str(uint64_t h, const char *s)
{
	return fnv_bytes(h, s ? s : "(null)", strlen(s ? s : "(null)") + 1);
}

/* the whole file, or `cap` bytes from each end when it is longer */
static int fnv_file(uint64_t *h, const char *path, long cap)
{
	FILE *f = fopen(path, "rb");
	unsigned char buf[65536];
	long size, done = 0;
	size_t got;

	if (!f)
		return -1;
	if (fseek(f, 0, SEEK_END) || (size = ftell(f)) < 0) {
		fclose(f);
		return -1;
	}
	rewind(f);
	*h = fnv_bytes(*h, &size, sizeof(size));
	if (size <= 2 * cap)
		cap = 0;                     /* short enough to read whole */
	while ((cap <= 0 || done < cap) &&
	       (got = fread(buf, 1, sizeof(buf), f)) > 0) {
		*h = fnv_bytes(*h, buf, got);
		done += (long)got;
	}
	if (cap > 0) {
		if (fseek(f, size - cap, SEEK_SET)) {
			fclose(f);
			return -1;
		}
		while ((got = fread(buf, 1, sizeof(buf), f)) > 0)
			*h = fnv_bytes(*h, buf, got);
	}
	fclose(f);
	return 0;
}

/* CHARSIU_NPU_W4_ACLIP is on: set, not empty, not "0" */
static const char *aclip_env(void)
{
	const char *ac = getenv("CHARSIU_NPU_W4_ACLIP");

	return ac && *ac && strcmp(ac, "0") ? ac : NULL;
}

/*
 * 1 when the weights can be cached at all, 0 when something outside any key
 * decides them. Asked once a tensor and answered from statics after the first.
 */
static int wcache_variant(char *out, size_t max)
{
	static int done, ok;
	static char v[24];

	if (!done) {
		const char *ac = aclip_env();
		const char *wf = getenv("CHARSIU_W4_FILE");
		const char *i8 = getenv("CHARSIU_NPU_INT8_LAYERS");
		const char *i8o = getenv("CHARSIU_NPU_INT8_ONLY");
		uint64_t h = 1469598103934665603ull;
		int any = 0;

		done = 1;
		ok = 1;
		v[0] = '\0';
		if (ac) {
			char num[64];

			any = 1;
			h = fnv_str(h, "aclip");
			snprintf(num, sizeof(num), "%u", ACLIP_VERSION);
			h = fnv_str(h, num);
			if (!strcmp(ac, "1"))
				h = fnv_str(h, "uniform");
			else if (fnv_file(&h, ac, 0))
				ok = 0;      /* named and unreadable: do not key on it */
			snprintf(num, sizeof(num), "%d",
				 strcmp(ac, "1") ? charsiu_env_flag(
					 "CHARSIU_NPU_W4_ACLIP_MEAN", 0) : 0);
			h = fnv_str(h, num);
			h = fnv_str(h, getenv("CHARSIU_NPU_W4_ACLIP_N")
				       ? getenv("CHARSIU_NPU_W4_ACLIP_N") : "20");
			h = fnv_str(h, getenv("CHARSIU_NPU_W4_ACLIP_STEP")
				       ? getenv("CHARSIU_NPU_W4_ACLIP_STEP")
				       : "0.025");
			h = fnv_str(h, getenv("CHARSIU_NPU_W4_ACLIP_LS")
				       ? getenv("CHARSIU_NPU_W4_ACLIP_LS") : "0");
		}
		/*
		 * WHICH TENSORS ARE EIGHT BITS is a decision outside the
		 * model, so the spec goes into the key as typed. Two spellings
		 * of one set key differently and only cost a rebuild.
		 */
		if (i8 && *i8) {
			any = 1;
			h = fnv_str(h, "int8");
			h = fnv_str(h, i8);
			h = fnv_str(h, i8o ? i8o : "");
		}
		if (wf && *wf) {
			FILE *f = fopen(wf, "rb");
			char magic[8];
			int v2 = f && fread(magic, 1, sizeof(magic), f)
					== sizeof(magic)
				 && !memcmp(magic, "CHW4GQ02", sizeof(magic));

			if (f)
				fclose(f);
			any = 1;
			h = fnv_str(h, "w4g");
			if (!v2 || fnv_file(&h, wf, 1l << 20))
				ok = 0;
		}
		if (any && ok)
			snprintf(v, sizeof(v), "|v%016llx",
				 (unsigned long long)h);
	}
	if (out)
		snprintf(out, max, "%s", v);
	return ok;
}

static int wcache_variant_ok(void)
{
	/* a dump is written from tensors as they are BUILT; one read back
	 * from the cache would be missing from it */
	const char *dp = getenv("CHARSIU_NPU_W4_ACLIP_DUMP");

	if (dp && *dp)
		return 0;
	return wcache_variant(NULL, 0);
}

static void wcache_setup(unsigned bits, uint64_t grp)
{
	const char *path = wc.overridden ? wc.path
					 : getenv("CHARSIU_NPU_CACHE");
	const char *stamp = wc.overridden ? wc.stamp
					  : getenv("CHARSIU_NPU_CACHE_STAMP");
	struct wcache_head h, want;

	if (wc.checked)
		return;
	wc.checked = 1;
	if (!path || !*path)
		return;
	/*
	 * THE CACHE HEADER HOLDS ONE `bits` FOR THE WHOLE FILE, and
	 * wcache_read validates a record's name, n, k and ngrp but not its
	 * width. That is safe while every tensor has the same width and is not
	 * safe the moment they do not, so a mixed model does not use the cache
	 * at all rather than use it carefully.
	 */
	/*
	 * A MIXED MODEL IS CACHED NOW (format 2): every record carries the
	 * byte count of its codes and the INT8_LAYERS spec is in the stamp.
	 * W4_ONLY still is not -- its own note says a truncated name can make
	 * the two files disagree about a width -- and neither is ROT.
	 */
	if (getenv("CHARSIU_NPU_W4_ONLY") || getenv("CHARSIU_NPU_ROT")) {
		fprintf(stderr, "charsiu: the weight cache is off -- this model "
			"narrows int4 by name or rotates K, and the cache "
			"header describes neither\n");
		return;
	}

	memset(&want, 0, sizeof(want));
	want.magic = WCACHE_MAGIC;
	want.format = WCACHE_FORMAT;
	want.quant = WCACHE_QUANT;
	want.bits = bits;
	/* the grid is part of what the codes mean, so it is part of the key --
	 * and so is the WIDTH q is held at, because the record is a straight
	 * copy of it. Bit 63 is the grid, bit 62 is npu_q_packed().
	 *
	 * BIT 61 IS W4_GROUP_FIT, AND IT IS HERE BECAUSE `grp` STOPPED
	 * STANDING FOR THE MODEL. This function runs once, on the FIRST
	 * tensor, so want.group is that tensor's group -- which was a fair
	 * summary while every tensor took the same width. With the fit on they
	 * do not: each takes the widest proper divisor of its own K. A model
	 * whose first staged tensor happens to be unaffected then produces the
	 * SAME key with the fit on and off, while every other tensor's codes
	 * differ.
	 *
	 * Nothing would be read wrongly even so -- wcache_read compares each
	 * record's ngrp against the tensor's current kgroup, and every case
	 * where the fit moves a group moves ngrp with it, so the first
	 * differing tensor is caught and the cache abandoned. But that is a
	 * downstream check doing a key's job, loudly and halfway through. The
	 * flag belongs in the key.
	 *
	 * This is the same fault the 2 -> 3 quant bump above records, arriving
	 * the same way: a header written once standing in for a decision made
	 * per tensor. */
	want.group = grp | (midrise_grid() ? (1ull << 63) : 0)
			 | (npu_q_packed() ? (1ull << 62) : 0)
			 | (charsiu_env_flag("CHARSIU_NPU_W4_GROUP_FIT", 0)
			    ? (1ull << 61) : 0)
			 | (charsiu_env_flag("CHARSIU_NPU_W4_GROUP_TAIL", 0)
			    ? (1ull << 60) : 0);
	{
		char var[24];
		int len;

		wcache_variant(var, sizeof(var));
		len = snprintf(want.stamp, sizeof(want.stamp), "%s%s",
			       stamp ? stamp : "", var);
		/* a stamp that would not fit would drop the variant's tail and
		 * key two different weight sets alike */
		if (len < 0 || (size_t)len >= sizeof(want.stamp)) {
			fprintf(stderr, "charsiu: the weight cache stamp is too "
				"long; the cache is off\n");
			return;
		}
	}

	wc.f = fopen(path, "rb");
	if (wc.f) {
		if (fread(&h, sizeof(h), 1, wc.f) == 1 &&
		    !memcmp(&h, &want, sizeof(h))) {
			struct stat sb;
			void *m = MAP_FAILED;

			if (!fstat(fileno(wc.f), &sb) && sb.st_size > 0)
				m = mmap(NULL, (size_t)sb.st_size,
					 PROT_READ | PROT_WRITE, MAP_PRIVATE,
					 fileno(wc.f), 0);
			wc.head = want;
			if (m != MAP_FAILED) {
				wc.map = m;
				wc.size = (size_t)sb.st_size;
				wc.off = sizeof(h);
			}
			if (charsiu_diag())
				fprintf(stderr, "charsiu: weight cache %s, "
					"reading%s\n", path,
					wc.map ? " (mapped)" : "");
			return;
		}
		fclose(wc.f);
		wc.f = NULL;
		fprintf(stderr, "charsiu: weight cache %s does not match this "
			"model or this quantiser, rebuilding\n", path);
	}
	snprintf(wc.final, sizeof(wc.final), "%s", path);
	snprintf(wc.tmp, sizeof(wc.tmp), "%s.tmp.%ld", path, (long)getpid());
	wc.f = fopen(wc.tmp, "wb");
	if (!wc.f) {
		fprintf(stderr, "charsiu: cannot write the weight cache %s\n",
			wc.tmp);
		return;
	}
	if (fwrite(&want, sizeof(want), 1, wc.f) != 1) {
		fclose(wc.f);
		wc.f = NULL;
		remove(wc.tmp);
		return;
	}
	{
		static int registered;

		if (!registered++)
			atexit(wcache_atexit);
	}
	wc.writing = 1;
	wc.head = want;
	if (charsiu_diag())
		fprintf(stderr, "charsiu: weight cache %s, writing\n", path);
}

/* one record's payload size: q goes to the file exactly as it is held */
static size_t wcache_qbytes(const struct npu_tensor *t)
{
	return (size_t)t->n * npu_q_stride_t(t);
}

/* the mapped reader's fread: n bytes at the cursor, or 0 at the end */
static int wc_take(void *dst, size_t n)
{
	if (wc.off > wc.size || wc.size - wc.off < n)
		return 0;
	if (dst)
		memcpy(dst, wc.map + wc.off, n);
	wc.off += n;
	return 1;
}

static int wcache_read(struct npu_tensor *t, const char *name)
{
	char nm[80];
	uint64_t n, k, ngrp, rqb;
	size_t qb;

	if (!wc.f || wc.writing)
		return 0;
	if (wc.map) {
		size_t at;

		if (!wc_take(nm, sizeof(nm)) || !wc_take(&n, sizeof(n)) ||
		    !wc_take(&k, sizeof(k)) || !wc_take(&ngrp, sizeof(ngrp)) ||
		    !wc_take(&rqb, sizeof(rqb))) {
			wc.map = NULL;
			fclose(wc.f);
			wc.f = NULL;
			wcache_unlink_current();
			return 0;
		}
		nm[sizeof(nm) - 1] = '\0';
		if (strcmp(nm, name) || n != t->n || k != t->k ||
		    ngrp != (t->kgroup ? (t->k + t->kgroup - 1) / t->kgroup : 1) ||
		    rqb != (uint64_t)wcache_qbytes(t))
			goto out_of_step;
		qb = wcache_qbytes(t);
		at = wc.off;
		if (!wc_take(NULL, qb) ||
		    !wc_take(t->scale, sizeof(float) * (size_t)(n * ngrp)) ||
		    !wc_take(t->wsum, sizeof(int32_t) * (size_t)n)) {
			wc.map = NULL;
			fclose(wc.f);
			wc.f = NULL;
			wcache_unlink_current();
			return 0;
		}
		/* the codes stay where they are; the malloc was never touched */
		charsiu_hostq_count(-(long long)qb);
		free(t->q);
		t->q = (int8_t *)(wc.map + at);
		t->q_mapped = 1;
		return 1;
	}
	if (fread(nm, 1, sizeof(nm), wc.f) != sizeof(nm) ||
	    fread(&n, sizeof(n), 1, wc.f) != 1 ||
	    fread(&k, sizeof(k), 1, wc.f) != 1 ||
	    fread(&ngrp, sizeof(ngrp), 1, wc.f) != 1 ||
	    fread(&rqb, sizeof(rqb), 1, wc.f) != 1) {
		fclose(wc.f);
		wc.f = NULL;
		wcache_unlink_current();
		return 0;
	}
	/*
	 * The records are written in the order the tensors are built and are
	 * read back in the same order, so a mismatch means the two runs did not
	 * ask for the same thing. Stop using the cache rather than hunt for the
	 * record: an out of order cache is a bug, not a case to handle.
	 */
	if (strcmp(nm, name) || n != t->n || k != t->k ||
	    ngrp != (t->kgroup ? (t->k + t->kgroup - 1) / t->kgroup : 1) ||
	    rqb != (uint64_t)wcache_qbytes(t)) {
out_of_step:
		fprintf(stderr, "charsiu: weight cache is out of step at %s, "
			"ignoring the rest of it and removing it, so the next "
			"load writes it again\n", name);
		fclose(wc.f);
		wc.f = NULL;
		/* the mapping stays: tensors already read point into it */
		wc.map = NULL;
		/*
		 * Left in place it was out of step on EVERY load after this:
		 * the header still matched, nothing rewrote it, and the whole
		 * model was quantised again each time with the cache "on".
		 */
		{
			const char *cp = wc.overridden ? wc.path
						       : getenv("CHARSIU_NPU_CACHE");

			if (cp && *cp)
				remove(cp);
		}
		return 0;
	}
	qb = wcache_qbytes(t);
	if (fread(t->q, 1, qb, wc.f) != qb ||
	    fread(t->scale, sizeof(float), (size_t)(n * ngrp), wc.f)
		    != (size_t)(n * ngrp))
		return 0;
	/* wsum is n int32 and recomputing it is a whole pass over the codes */
	if (fread(t->wsum, sizeof(int32_t), (size_t)n, wc.f) != (size_t)n)
		return 0;
	return 1;
}

static void wcache_write(const struct npu_tensor *t, const char *name)
{
	char nm[80];
	uint64_t n = t->n, k = t->k;
	uint64_t ngrp = t->kgroup ? (k + t->kgroup - 1) / t->kgroup : 1;
	size_t qb = wcache_qbytes(t);
	uint64_t wqb = qb;

	if (!wc.f || !wc.writing)
		return;
	memset(nm, 0, sizeof(nm));
	snprintf(nm, sizeof(nm), "%s", name);
	if (fwrite(nm, 1, sizeof(nm), wc.f) != sizeof(nm) ||
	    fwrite(&n, sizeof(n), 1, wc.f) != 1 ||
	    fwrite(&k, sizeof(k), 1, wc.f) != 1 ||
	    fwrite(&ngrp, sizeof(ngrp), 1, wc.f) != 1 ||
	    fwrite(&wqb, sizeof(wqb), 1, wc.f) != 1)
		goto bad;
	if (fwrite(t->q, 1, qb, wc.f) != qb)
		goto bad;
	if (fwrite(t->scale, sizeof(float), (size_t)(n * ngrp), wc.f)
	    != (size_t)(n * ngrp) ||
	    fwrite(t->wsum, sizeof(int32_t), (size_t)n, wc.f) != (size_t)n)
		goto bad;
	return;
bad:
	/* a truncated cache would be read back as garbage next time, and the
	 * header would still match. Drop it. */
	fprintf(stderr, "charsiu: the weight cache could not be written; "
		"removing it\n");
	fclose(wc.f);
	wc.f = NULL;
	wc.writing = 0;
	remove(wc.tmp);
}

/*
 * ONE RANGE OF OUTPUT CHANNELS. Rows do not talk to each other: each writes
 * its own k bytes of q, its own ngrp scales and its own wsum, and reads the
 * weight file through gguf_row_f32, which only ever writes the buffer it is
 * handed. So the whole of quantisation splits over the pool that the decode
 * already has -- and a cold start was 7.9 seconds of it on the board, on one
 * core, while three sat idle.
 *
 * THE ONE THING THAT DOES CROSS ROWS is the squared error the --info
 * diagnostic accumulates, so a run that asks for it stays serial rather than
 * growing a lock for a number nothing in the decode reads.
 */
struct qrows {
	struct npu_tensor *t;
	const struct gguf_tensor *w;
	uint64_t k, ngrp, grp;
	unsigned bits;
	float qmax;
	int w4sym, w4clip, rms, midrise;
	/*
	 * THE ROW STRIDE IS NOT k ANY MORE. Read once here rather than per
	 * row: npu_q_stride goes through npu_q_packed, which is a getenv behind
	 * a static, and this struct is what the whole quantiser reads its
	 * constants out of for exactly that reason.
	 */
	size_t stride;
	int pk;
	double se, sw;
	/*
	 * CHARSIU_NPU_W4_ACLIP: per k weights of the rounding error, NULL
	 * when off. h is E[x*x] (times kscale^2 under AWQ, since the row has
	 * been divided by it), mu is E[x] (NULL unless the mean term is on).
	 */
	const double *h, *mu;
	int acn, als;
	double astep;
	/* a shipped table's steps for this tensor (see ACLIP_TABLE_MAGIC):
	 * used in place of the search, NULL when there is none */
	const float *dtab;
};

/*
 * CHARSIU_NPU_ROT=B: A CALIBRATION-FREE ROTATION OF K, int4 tensors only, on
 * the CPU reference (no device path reads it; the RK3588 backend refuses
 * int4 and the RK3576 one never sees t->rot set without this variable).
 *
 * y = W x = (W H)(H^T x) for any orthonormal H. With H block diagonal, each
 * block a B x B Hadamard scaled by 1 / sqrt(B) (symmetric, its own inverse),
 * a weight row's outliers are spread over the block before it is quantised
 * to int4, and the activation's before it is quantised to int8. A block
 * never crosses a quantisation group, so a K slice of the group's width is
 * still a whole number of blocks and the slices stay independent: the block
 * is B where B divides the group and K, else rotation is off for the
 * tensor. The idea is QuaRot/QQQ's (an AGPL project runs its W4A8 on a
 * checkpoint rotated offline); this is a load-time, per-tensor version of
 * it, written here, with no calibration and no change to the model file.
 */
static unsigned rot_block(uint64_t k, uint64_t grp)
{
	static long b = -1;

	if (b < 0) {
		const char *e = getenv("CHARSIU_NPU_ROT");

		b = e ? atol(e) : 0;
		if (b < 2 || (b & (b - 1)))
			b = 0;
		/* THE CPU REFERENCE ONLY, AND ONLY ITS w4a8 ARM: no device path
		 * rotates the activation, and the A16 loop reads a->f as it is */
		if (b && (charsiu_env_flag("CHARSIU_NPU", 1) ||
			  charsiu_env_flag("CHARSIU_NPU_A16", 0))) {
			fprintf(stderr, "charsiu: CHARSIU_NPU_ROT is the CPU reference's "
				"w4a8 only (CHARSIU_NPU=0, no CHARSIU_NPU_A16); off\n");
			b = 0;
		}
	}
	return b && grp % (uint64_t)b == 0 && k % (uint64_t)b == 0 ? (unsigned)b : 0;
}

/* x[0 .. n) through n / b orthonormal Hadamard blocks of b, in place */
static void rot_apply(float *x, uint64_t n, unsigned b)
{
	const float s = 1.0f / sqrtf((float)b);

	for (uint64_t o = 0; o < n; o += b) {
		float *v = x + o;

		for (unsigned h = 1; h < b; h <<= 1)
			for (unsigned i = 0; i < b; i += 2 * h)
				for (unsigned j = i; j < i + h; j++) {
					float a = v[j], c = v[j + h];

					v[j] = a + c;
					v[j + h] = a - c;
				}
		for (unsigned i = 0; i < b; i++)
			v[i] *= s;
	}
}

/*
 * THE OUTPUT ERROR OF ONE GROUP AT ONE SCALE, under the calibration
 * activations: E[(e . x)^2] with e = w - d*q. With only the diagonal second
 * moment this is sum h_i e_i^2; with the mean, x is taken as independent
 * coordinates with mean mu, which adds (sum mu_i e_i)^2 - sum mu_i^2 e_i^2.
 * Codes are clamped to [-8, 7] exactly as the quantiser below writes them.
 */
static double aclip_err(const float *row, uint64_t lo, uint64_t hi, float dc,
			const double *h, const double *mu)
{
	double err = 0.0, me = 0.0;

	for (uint64_t i = lo; i < hi; i++) {
		int v = (int)lrintf(row[i] / dc);
		double e;

		if (v > 7) v = 7;
		if (v < -8) v = -8;
		e = (double)row[i] - (double)v * dc;
		if (mu) {
			err += (h[i] - mu[i] * mu[i]) * e * e;
			me += mu[i] * e;
		} else {
			err += h[i] * e * e;
		}
	}
	return err + me * me;
}

/*
 * THE SHIPPED FORM IS THE SEARCH'S ANSWER, NOT ITS QUESTION.
 *
 * The statistics (<calib>.sq) let a board run the search itself: 78 s of
 * staging for Qwen3-0.6B on an RK3576 against 5.4 s plain, and more for every
 * bigger model. What the search produces is one step per row per group -- the
 * value t->scale would hold anyway -- and the codes follow from the step by
 * the same rounding the plain quantiser does. So the file a zoo model ships
 * with is those steps: ACLIP_TABLE_MAGIC, a u32 length and that many bytes
 * of text (llama_load reads "md5=<the gguf's md5> size=<its bytes>" in it
 * to decide whether the file belongs to the model), then per tensor
 *
 *     char name[80]; u64 n, k, grp; float step[n * ceil(k / grp)]
 *
 * in t->scale's order. A tensor is taken only when n, k and the group are the
 * ones it is being built at, without AWQ, and every step is finite; anything
 * else keeps the plain step and says so once. Loading it costs what the plain
 * quantiser costs, and the codes are those the search would have written,
 * since the step is the only thing the search decides.
 *
 * CHARSIU_NPU_W4_ACLIP_DUMP=<path> writes one, with an empty text, from a
 * run that searched; tools/aclip_pack.py puts the model's md5 in the text.
 */
#define ACLIP_TABLE_MAGIC "CSACLIP2"

/* 1 when the file starts with ACLIP_TABLE_MAGIC; f is left past the text */
static int aclip_is_table(FILE *f)
{
	char magic[8];
	uint32_t tl;

	if (f && fread(magic, 1, sizeof(magic), f) == sizeof(magic) &&
	    !memcmp(magic, ACLIP_TABLE_MAGIC, sizeof(magic)) &&
	    fread(&tl, sizeof(tl), 1, f) == 1 && !fseek(f, (long)tl, SEEK_CUR))
		return 1;
	if (f)
		rewind(f);
	return 0;
}

/* this tensor's steps out of a table, or NULL */
static float *aclip_table_read(FILE *f, const char *name, uint64_t n,
			       uint64_t k, uint64_t grp, uint64_t ngrp)
{
	char nm[80];
	uint64_t hd[3];

	while (fread(nm, 1, sizeof(nm), f) == sizeof(nm) &&
	       fread(hd, sizeof(hd[0]), 3, f) == 3) {
		uint64_t rn = hd[0], rk = hd[1], rg = hd[2];
		uint64_t rng = rg ? (rk + rg - 1) / rg : 1;
		float *d;

		nm[sizeof(nm) - 1] = '\0';
		if (strcmp(nm, name) || rn != n || rk != k || rg != grp) {
			if (fseek(f, (long)(rn * rng * sizeof(float)), SEEK_CUR))
				return NULL;
			continue;
		}
		d = malloc((size_t)(n * ngrp) * sizeof(float));
		if (!d || fread(d, sizeof(float), n * ngrp, f) != n * ngrp) {
			free(d);
			return NULL;
		}
		for (uint64_t i = 0; i < n * ngrp; i++)
			if (!isfinite(d[i])) {
				free(d);
				return NULL;
			}
		return d;
	}
	return NULL;
}

/* append this tensor's steps to CHARSIU_NPU_W4_ACLIP_DUMP */
static void aclip_table_dump(const struct npu_tensor *t, const char *name,
			     uint64_t n, uint64_t k, uint64_t grp,
			     uint64_t ngrp)
{
	static FILE *f;
	static int failed;
	const char *p = getenv("CHARSIU_NPU_W4_ACLIP_DUMP");
	char nm[80] = { 0 };
	uint64_t hd[3] = { n, k, grp };

	if (!p || !*p || failed)
		return;
	if (!f) {
		uint32_t z = 0;

		f = fopen(p, "wb");
		if (!f || fwrite(ACLIP_TABLE_MAGIC, 1, 8, f) != 8 ||
		    fwrite(&z, sizeof(z), 1, f) != 1) {
			fprintf(stderr, "charsiu: cannot write %s\n", p);
			failed = 1;
			return;
		}
	}
	snprintf(nm, sizeof(nm), "%s", name);
	if (fwrite(nm, 1, sizeof(nm), f) != sizeof(nm) ||
	    fwrite(hd, sizeof(hd[0]), 3, f) != 3 ||
	    fwrite(t->scale, sizeof(float), n * ngrp, f) != n * ngrp ||
	    fflush(f)) {
		fprintf(stderr, "charsiu: cannot write %s\n", p);
		failed = 1;
	}
}

/*
 * WHAT EIGHT BITS WOULD BUY A TENSOR, under the same calibration activations
 * the step search used: per row the expected squared output error of the int4
 * codes at the steps just chosen, that of the int8 codes the quantiser would
 * write instead (one step a row, absmax / 127), and the expected squared
 * output itself, summed over rows. CHARSIU_NPU_W4_ACLIP_ERR=<path> appends
 * "name n k err4 err8 act8 act8s out" a tensor from a run that searches: act8
 * is what rounding the activation to int8 adds and act8s the same with the
 * outlier split on (<sq>.ae; both 0 without that file). The inputs are taken as independent
 * with the recorded mean and second moment, as in the search.
 */
struct i8gain {
	const struct npu_tensor *t;
	const struct gguf_tensor *w;
	uint64_t k, grp, ngrp;
	const double *h, *mu, *ae;
	double *row;            /* err4, err8, act8, act8s, out of every row: summed in
				 * row order, so no thread count moves a bit */
};

static void i8gain_rows(void *vc, uint64_t r0, uint64_t nr)
{
	struct i8gain *c = vc;
	float *row = malloc((size_t)c->k * sizeof(float));

	if (!row)
		return;
	for (uint64_t r = r0; r < r0 + nr; r++) {
		double r4 = 0.0, r8 = 0.0, ra = 0.0, rs = 0.0, ro = 0.0, m4 = 0.0, m8 = 0.0, mo = 0.0;
		float amax = 0.0f, d8;

		gguf_row_f32(c->w, r, row);
		for (uint64_t i = 0; i < c->k; i++)
			if (fabsf(row[i]) > amax)
				amax = fabsf(row[i]);
		if (amax == 0.0f)
			continue;
		d8 = amax / 127.0f;
		for (uint64_t g = 0; g < c->ngrp; g++) {
			uint64_t lo = g * c->grp, hi = lo + c->grp;
			float d = c->t->scale[r * c->ngrp + g];

			if (hi > c->k || g + 1 == c->ngrp)
				hi = c->k;
			for (uint64_t i = lo; i < hi; i++) {
				double x = row[i], mu = c->mu[i];
				double var = c->h[i] - mu * mu, a4 = 0.0, a8;

				if (var < 0.0)
					var = 0.0;
				if (d != 0.0f) {
					int v = (int)lrintf(row[i] / d);

					v = v > 7 ? 7 : v < -8 ? -8 : v;
					a4 = x - (double)v * d;
				}
				a8 = x - (double)lrintf(row[i] / d8) * d8;
				r4 += var * a4 * a4;
				r8 += var * a8 * a8;
				ro += var * x * x;
				if (c->ae) {
					ra += c->ae[i] * x * x;
					rs += c->ae[c->k + i] * x * x;
				}
				m4 += mu * a4;
				m8 += mu * a8;
				mo += mu * x;
			}
		}
		r4 += m4 * m4;
		r8 += m8 * m8;
		ro += mo * mo;
		c->row[5 * r] = r4;
		c->row[5 * r + 1] = r8;
		c->row[5 * r + 2] = ra;
		c->row[5 * r + 3] = rs;
		c->row[5 * r + 4] = ro;
	}
	free(row);
}

/* this tensor's record of <CHARSIU_NPU_W4_ACLIP>.ae, or NULL */
static double *act8_read(const char *name, uint64_t k)
{
	const char *ac = aclip_env();
	char path[4300], nm[80];
	double *v = NULL;
	uint64_t kk;
	FILE *f;

	if (!ac || snprintf(path, sizeof(path), "%s.ae", ac) >= (int)sizeof(path))
		return NULL;
	f = fopen(path, "rb");
	while (f && fread(nm, 1, sizeof(nm), f) == sizeof(nm) &&
	       fread(&kk, sizeof(kk), 1, f) == 1) {
		nm[sizeof(nm) - 1] = '\0';
		if (strcmp(nm, name) || kk != k) {
			if (fseek(f, (long)(2 * kk * sizeof(double)), SEEK_CUR))
				break;
			continue;
		}
		v = malloc((size_t)(2 * k) * sizeof(*v));
		if (v && fread(v, sizeof(*v), 2 * k, f) != 2 * k) {
			free(v);
			v = NULL;
		}
		break;
	}
	if (f)
		fclose(f);
	return v;
}

static void i8gain_dump(const struct npu_tensor *t, const struct gguf_tensor *w,
			uint64_t n, uint64_t k, uint64_t grp, uint64_t ngrp,
			const double *hmu)
{
	const char *p = getenv("CHARSIU_NPU_W4_ACLIP_ERR");
	struct i8gain c = { t, w, k, grp, ngrp, hmu, hmu + k,
			    NULL, NULL };
	double e4 = 0.0, e8 = 0.0, a8 = 0.0, as = 0.0, out = 0.0;
	double *ae;
	FILE *f;

	if (!p || !*p || !(c.row = calloc(5 * n, sizeof(double))))
		return;
	ae = act8_read(w->name, k);
	c.ae = ae;
	charsiu_parallel_for(i8gain_rows, &c, n);
	for (uint64_t r = 0; r < n; r++) {
		const double *v = c.row + 5 * r;

		e4 += v[0];
		e8 += v[1];
		a8 += v[2];
		as += v[3];
		out += v[4];
	}
	free(c.row);
	free(ae);
	f = fopen(p, "a");
	if (!f) {
		fprintf(stderr, "charsiu: cannot write %s\n", p);
		return;
	}
	fprintf(f, "%s %llu %llu %.6e %.6e %.6e %.6e %.6e\n", w->name,
		(unsigned long long)n, (unsigned long long)k, e4, e8,
		a8, as, out);
	fclose(f);
}

static float aclip_search(const float *row, uint64_t lo, uint64_t hi,
			  float vmax, const struct qrows *c)
{
	float bases[2] = { vmax / -8.0f, vmax / 7.0f };
	float bestd = bases[0];
	double best = -1.0;

	if (vmax == 0.0f)
		return 0.0f;
	for (int b = 0; b < 2; b++) {
		for (int ci = 0; ci <= c->acn; ci++) {
			float dc = bases[b] * (float)(1.0 - c->astep * ci);
			double err;

			if (dc == 0.0f)
				continue;
			err = aclip_err(row, lo, hi, dc, c->h, c->mu);
			if (best < 0.0 || err < best) {
				best = err;
				bestd = dc;
			}
		}
	}
	/*
	 * Optional least squares refit of the step for the codes the best
	 * candidate chose, under the same weighting, kept only if it lowers
	 * the error after the codes are re-rounded at it. The mean term is
	 * left out of the refit and in the acceptance test.
	 */
	for (int it = 0; it < c->als; it++) {
		double num = 0.0, den = 0.0, err;
		float nd;

		for (uint64_t i = lo; i < hi; i++) {
			int v = (int)lrintf(row[i] / bestd);

			if (v > 7) v = 7;
			if (v < -8) v = -8;
			num += c->h[i] * (double)row[i] * v;
			den += c->h[i] * (double)v * v;
		}
		if (den <= 0.0)
			break;
		nd = (float)(num / den);
		if (nd == 0.0f || nd == bestd)
			break;
		err = aclip_err(row, lo, hi, nd, c->h, c->mu);
		if (err >= best)
			break;
		best = err;
		bestd = nd;
	}
	return bestd;
}

static void quant_rows(void *vc, uint64_t r0, uint64_t nr)
{
	struct qrows *c = vc;
	struct npu_tensor *t = c->t;
	const struct gguf_tensor *w = c->w;
	const uint64_t k = c->k, ngrp = c->ngrp, grp = c->grp;
	const unsigned bits = c->bits;
	const float qmax = c->qmax;
	const int w4sym = c->w4sym, w4clip = c->w4clip;
	const int rms = c->rms, midrise = c->midrise;
	const size_t stride = c->stride;
	const int pk = c->pk;
	double se = 0.0, sw = 0.0;
	float *row = malloc((size_t)k * sizeof(float));
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	const int fast8 = bits == 8 && ngrp == 1 && !pk && !rms && qmax == 127.0f &&
			  !charsiu_env_flag("CHARSIU_QUANT8_SCALAR", 0);
#endif

	if (!row)
		return;
	for (uint64_t r = r0; r < r0 + nr; r++) {
		int8_t *dst = t->q + r * stride;
		int32_t sum = 0;

		gguf_row_f32(w, r, row);
		if (t->kscale)
			for (uint64_t i = 0; i < k; i++)
				row[i] /= t->kscale[i];
		if (t->rot)
			rot_apply(row, k, t->rot);
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
		/*
		 * EIGHT BITS, ONE SCALE A ROW, NO DIAGNOSTIC: the RK3588's every
		 * tensor, and the bulk of its staging. The same arithmetic as the
		 * loop below, four lanes at a time: the largest |w| (a max, so the
		 * order it is taken in cannot change it), d = amax / 127, the
		 * product w * (1 / d) rounded to nearest, ties to even, which is
		 * what lrintf does in the default rounding mode and what FCVTNS
		 * does always, clamped to +-127. tests/quant8_neon.c holds the
		 * codes, scales and sums to the scalar loop's (CHARSIU_NO_NEON).
		 */
		if (fast8) {
			float32x4_t am = vdupq_n_f32(0.0f);
			int32x4_t vs = vdupq_n_s32(0);
			float amax = 0.0f, d, id;
			uint64_t i = 0;

			for (; i + 4 <= k; i += 4)
				am = vmaxq_f32(am, vabsq_f32(vld1q_f32(row + i)));
			amax = vmaxvq_f32(am);
			for (; i < k; i++)
				if (fabsf(row[i]) > amax)
					amax = fabsf(row[i]);
			d = amax / qmax;
			id = d != 0.0f ? 1.0f / d : 0.0f;
			t->scale[r] = d;
			{
				const float32x4_t vid = vdupq_n_f32(id);
				const int32x4_t hi = vdupq_n_s32(127), lo = vdupq_n_s32(-127);

				for (i = 0; i + 8 <= k; i += 8) {
					int32x4_t a = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + i), vid));
					int32x4_t b = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + i + 4), vid));
					int16x8_t h;

					a = vmaxq_s32(vminq_s32(a, hi), lo);
					b = vmaxq_s32(vminq_s32(b, hi), lo);
					vs = vaddq_s32(vs, vaddq_s32(a, b));
					h = vcombine_s16(vmovn_s32(a), vmovn_s32(b));
					vst1_s8(dst + i, vmovn_s16(h));
				}
				sum = vaddvq_s32(vs);
				for (; i < k; i++) {
					int v = (int)lrintf(row[i] * id);

					if (v > 127) v = 127;
					if (v < -127) v = -127;
					dst[i] = (int8_t)v;
					sum += v;
				}
			}
			t->wsum[r] = sum;
			continue;
		}
#endif
		for (uint64_t g = 0; g < ngrp; g++) {
		uint64_t lo = g * grp, hi = lo + grp < k ? lo + grp : k;
		float amax = 0.0f, vmax = 0.0f, d, id;

		/*
		 * ONE PASS, and it carries the SIGNED extreme with it.
		 *
		 * The int4 branch below used to walk the group a SECOND time to
		 * find the signed value of largest magnitude, calling fabsf on
		 * the running maximum every iteration as well. That second pass
		 * is the whole of int4's extra load cost: 3.37 ns a weight
		 * against int8's 2.00, measured over 440 million weights of the
		 * real model with three repeats.
		 */
		for (uint64_t i = lo; i < hi; i++) {
			float a = fabsf(row[i]);

			if (a > amax) {
				amax = a;
				vmax = row[i];
			}
		}
		/*
		 * SYMMETRIC, and 127 rather than 128: the hardware's operand is
		 * a byte biased by 128, so -128 has no positive partner and a
		 * scale built on it would make the largest weight unreachable in
		 * one direction.
		 */
		/*
		 * USE ALL SIXTEEN LEVELS. amax/7 is symmetric and throws away
		 * -8, which is one level of the sixteen a nibble has -- and
		 * q4_0, the yardstick this is measured against, takes the
		 * element of largest magnitude and divides by -8 so the range is
		 * [-8, 7]. Round 335's first int4 numbers were a fifteen level
		 * quantiser being compared against a sixteen level one.
		 * CHARSIU_NPU_W4_SYM restores the symmetric version.
		 */
		if (bits == 4 && midrise) {
			/*
			 * THE VENDOR'S GRID, and it has no code for zero.
			 *
			 * Their weight bytes, read straight out of the capture,
			 * are symmetric under u -> ~u: counts 232704 at code 0
			 * against 231852 at code 15, 152658 at 1 against 156566
			 * at 14, all the way in. Read as two's complement s the
			 * mean is -0.5; read as s + 0.5 it is -0.026, and three
			 * separate megabytes agree. So their levels are
			 * +-0.5, +-1.5 ... +-7.5 times a step: sixteen levels
			 * used symmetrically, with no code spent on an exact
			 * zero that a Gaussian almost never lands on.
			 *
			 * w = (s + 0.5) * d, so d is the largest magnitude over
			 * 7.5 and s = w/d - 0.5 rounded. The hardware computes
			 * sum(s * a) either way; the half step becomes
			 * 0.5 * d * sum(a), one number a channel a token, which
			 * npudev adds at the accumulate.
			 *
			 * AND IT MEASURED WORSE, so it is OFF by default and
			 * kept only as the record of a refuted idea. On the
			 * host with the real model:
			 *
			 *   RTN     g2048  "Paris is the most populous city...
			 *                   most famous... most beautiful"
			 *   MIDRISE g2048  "a property property one time
			 *                   around. I can make it happen"
			 *   RTN     g1024  "The Eiffel Tower... The Louvre
			 *                   Museum... The Mona Lisa"
			 *   MIDRISE g1024  "the total number of employees of
			 *                   the company is the total number"
			 *
			 * AND THE NEGATIVE WAS PREDICTABLE, which is the part
			 * worth remembering. A grid with no zero forces every
			 * near zero weight to +-0.5d, and network weights are
			 * strongly peaked at zero, so midtread beats midrise on
			 * exactly this kind of distribution. I reasoned from
			 * "the vendor's histogram is symmetric, so their grid
			 * must be better" and had the implication backwards.
			 *
			 * Their histogram is still symmetric about the 15/0
			 * boundary. That is as consistent with a CALIBRATED
			 * quantiser whose codes come out shifted as it is with
			 * a midrise grid, and the calibrated reading is the one
			 * that also explains their quality at one scale a row.
			 */
			d = amax / 7.5f;
		} else if (bits == 4 && !w4sym) {
			d = vmax / -8.0f;
			/*
			 * absmax IS THE WRONG SCALE FOR FOUR BITS, and it is
			 * the cheapest thing to fix. One outlier in two thousand
			 * weights sets the step for all of them, so every other
			 * weight rounds into a grid that is far too coarse.
			 *
			 * Search the clip instead: try the scale shrunk by a
			 * factor and keep whichever minimises the squared error
			 * of the row. Nothing is stored -- the chosen d is the
			 * per channel scale that would have been stored anyway
			 * -- and nothing changes on the hardware. This is the
			 * cheap half of what a calibrating quantiser does.
			 *
			 * MEASURED AND IT IS WORSE: KL went 0.0989 to 0.2084
			 * and 0.3660 to 0.5535 on two prompts. Minimising the
			 * WEIGHT error clips exactly the large weights that
			 * carry the output, which is why AWQ and GPTQ optimise
			 * the OUTPUT error against calibration activations
			 * instead. Off by default, kept as the control that
			 * says a weight space objective is the wrong one.
			 */
			if (c->dtab) {
				d = c->dtab[r * ngrp + g];
			} else if (c->h) {
				d = aclip_search(row, lo, hi, vmax, c);
			} else if (w4clip) {
				/* best_err, in Latin letters. This was spelt
				 * with a CYRILLIC small ie where the final e
				 * should be, in all four places, so it built
				 * and ran and `grep beste` found nothing. */
				double best_err = -1.0;
				float bestd = d;
				int ci;

				for (ci = 0; ci <= 20; ci++) {
					float dc = d * (1.0f - 0.025f * ci);
					double err = 0.0;

					if (dc == 0.0f)
						continue;
					for (uint64_t i = lo; i < hi; i++) {
						int v = (int)lrintf(row[i] / dc);
						double e;

						if (v > 7) v = 7;
						if (v < -8) v = -8;
						e = (double)row[i] - (double)v * dc;
						err += e * e;
					}
					if (best_err < 0.0 || err < best_err) {
						best_err = err;
						bestd = dc;
					}
				}
				d = bestd;
			}
		} else {
			d = amax / qmax;
		}
		id = d != 0.0f ? 1.0f / d : 0.0f;
		t->scale[r * ngrp + g] = d;

		for (uint64_t i = lo; i < hi; i++) {
			int v = (int)lrintf(midrise && bits == 4
					    ? row[i] * id - 0.5f
					    : row[i] * id);

			if (bits == 4 && (!w4sym || midrise)) {
				if (v > 7) v = 7;
				if (v < -8) v = -8;
			} else {
				if (v > (int)qmax) v = (int)qmax;
				if (v < -(int)qmax) v = -(int)qmax;
			}
			q_put(dst, i, v, pk);
			sum += v;
			/*
			 * A DIAGNOSTIC, AND IT COSTS ABOUT 3%. I guessed a
			 * third before measuring it, and three repeats on the
			 * real model say 3.37 ns a weight against 3.46. Two
			 * doubles multiplied and accumulated for every
			 * weight in the model, 1.24 billion times, to produce
			 * ONE number per tensor that nothing in the decode
			 * reads: t->rms_rel, which is printed by --info.
			 * CHARSIU_NPU_RMS turns it back on for the rounds that
			 * want it.
			 */
			if (rms) {
				double e = (double)row[i]
					 - ((double)v + (midrise && bits == 4
							 ? 0.5 : 0.0)) * d;

				se += e * e;
				sw += (double)row[i] * (double)row[i];
			}
		}
		}
		t->wsum[r] = sum;
	}
	c->se += se;
	c->sw += sw;
	free(row);
}

/*
 * CHARSIU_W4_FILE IS ONE BYTE A CODE AND q MAY NOT BE. The offline format is
 * documented below as n*k signed bytes and nothing about it changes here -- a
 * file prepared by tools/gptq.py months ago still loads -- so the rows are read
 * one at a time into a k byte scratch and packed on the way in. The straight
 * fread this replaced would now write twice the length of the buffer.
 */
static int w4file_codes(FILE *f, struct npu_tensor *t, uint64_t n, uint64_t k)
{
	const int pk = t->packed;
	const size_t stride = npu_q_stride_t(t);
	int8_t *scratch = malloc((size_t)k);
	uint64_t r, i;

	if (!scratch)
		return 0;
	for (r = 0; r < n; r++) {
		if (fread(scratch, 1, (size_t)k, f) != (size_t)k) {
			free(scratch);
			return 0;
		}
		for (i = 0; i < k; i++)
			q_put(t->q + r * stride, i, scratch[i], pk);
	}
	free(scratch);
	return 1;
}

/* the v2 offline format's magic; see the CHARSIU_W4_FILE block below */
#define W4G_MAGIC "CHW4GQ02"

/* counted so a run can say how much of the model came from the file */
static unsigned w4file_loaded, w4file_missed;

unsigned npu_w4file_count(unsigned *missed)
{
	if (missed)
		*missed = w4file_missed;
	return w4file_loaded;
}

/*
 * One v2 record's codes and scales, read into scratch and checked BEFORE
 * anything in t is touched. A code outside the nibble range is refused rather
 * than clamped: it means the file is not what it says it is.
 */
static int w4file_v2(FILE *f, struct npu_tensor *t, uint64_t n, uint64_t k,
		     uint64_t ngrp)
{
	const int pk = t->packed;
	const size_t stride = npu_q_stride_t(t);
	int8_t *codes = malloc((size_t)n * k);
	float *sc = malloc((size_t)n * ngrp * sizeof(float));
	uint64_t r, i;
	int ok = codes && sc
		&& fread(codes, 1, (size_t)n * k, f) == (size_t)n * k
		&& fread(sc, sizeof(float), (size_t)(n * ngrp), f)
			== (size_t)(n * ngrp);

	for (i = 0; ok && i < n * k; i++)
		if (codes[i] < -8 || codes[i] > 7)
			ok = 0;
	for (i = 0; ok && i < n * ngrp; i++)
		if (!isfinite(sc[i]))
			ok = 0;
	if (ok) {
		for (r = 0; r < n; r++) {
			memset(t->q + r * stride, 0, stride);
			for (i = 0; i < k; i++)
				q_put(t->q + r * stride, i, codes[r * k + i],
				      pk);
		}
		memcpy(t->scale, sc, (size_t)n * ngrp * sizeof(float));
	}
	free(codes);
	free(sc);
	return ok;
}

/*
 * The width npu_tensor_build gives a tensor of this name: CHARSIU_NPU_W4V (or
 * _W4) and CHARSIU_NPU_W4_ONLY choose four bits, CHARSIU_NPU_INT8_LAYERS and
 * _INT8_ONLY take some back to eight. One function, so the memory budget
 * (src/membudget.c) sizes the copy the quantiser makes and not a guess of it.
 */
unsigned npu_weight_bits(const char *name)
{
	const char *w4only = getenv("CHARSIU_NPU_W4_ONLY");
	/* CHARSIU_NPU_W4V, the int4 DECODE path, implies int4 weights: one
	 * switch cannot select the layout and registers while another leaves
	 * the quantiser at eight bits. */
	unsigned bits = w4_env() && (!w4only || strstr(name, w4only)) ? 4 : 8;

	if (bits == 4 && int8_spec_match(getenv("CHARSIU_NPU_INT8_LAYERS"), name) &&
	    name_in_list(getenv("CHARSIU_NPU_INT8_ONLY"), name))
		bits = 8;
	return bits;
}

int npu_tensor_build(struct npu_tensor *t, const struct gguf_tensor *w)
{
	uint64_t n = w->ne[1], k = w->ne[0];
	float *row;
	double se = 0.0, sw = 0.0;

	/*
	 * THE AWQ PAIR, SET HERE RATHER THAN ASSUMED OF THE CALLER. Both
	 * callers today hand this a zeroed tensor -- npupool calloc's its
	 * array and npu_slice_test writes `= { 0 }` -- and the factor is only
	 * ever allocated further down, so nothing is leaked by this.
	 *
	 * It matters because the two fields are read as a PAIR by three
	 * places now: the group gate, the batched pack, and the input reuse
	 * key. A garbage kshash beside a NULL kscale would not crash; it
	 * would make one device's cached input look like another tensor's
	 * for the rest of the run, and that is a wrong answer in fluent
	 * sentences. A field whose zero value means "no factor" should not
	 * depend on the caller having remembered.
	 */
	t->kscale = NULL;
	t->kshash = 0;
	t->rot = 0;

	/*
	 * THE ACCURACY QUESTION int4 HAS TO ANSWER BEFORE IT IS WORTH WIRING
	 * IN. The hardware's coefficient buffer carries ONE multiplier per
	 * output channel, so charsiu's NPU weights are quantised per channel --
	 * fine at eight bits, and q4_0 uses a scale every 32 weights precisely
	 * because four bits per channel is not.
	 *
	 * But K is sliced anyway (KMAX), and acc_out makes a K split exact, so
	 * a slice can carry its own scale for free. CHARSIU_NPU_W4_GROUP asks
	 * what that buys: the weights are quantised in groups of that many k,
	 * with a scale each, which is what the runtime would actually get.
	 * CHARSIU_NPU_W4 alone is one scale for the whole row, the worst case.
	 */
	/*
	 * CHARSIU_NPU_W4_ONLY narrows int4 to the tensors whose name contains a
	 * substring, so "ffn" puts the feed forward -- which is 65% of the
	 * bytes a token moves -- at four bits and leaves attention at eight.
	 * Most of the saving for a fraction of the error, if the error turns
	 * out to live in attention.
	 */
	unsigned bits = npu_weight_bits(w->name);

	/*
	 * CHARSIU_NPU_INT8_LAYERS keeps a range of blocks at EIGHT bits while
	 * the rest stay at four. Layers 0 and 1 are 12.5% of the weight bytes
	 * and carry 44% of the four-bit damage, and eight bits on just those
	 * two beats a group of 128 on all sixteen -- ppl 24.28 against 26.94,
	 * two thirds of the whole distance to lossless, for +12.5% of bytes.
	 *
	 * This only became affordable when the width moved onto the tensor:
	 * CHARSIU_NPU_W4_ONLY expresses the same mix but unpacks EVERY tensor,
	 * so it costs a byte a code throughout, which is what all int8 costs.
	 */
	uint64_t grp = getenv("CHARSIU_NPU_W4_GROUP")
		? (uint64_t)atoi(getenv("CHARSIU_NPU_W4_GROUP")) : k;
	/*
	 * READ ONCE. These two sat inside loops over every weight in the
	 * tensor, and getenv walks the environment with a strcmp per entry.
	 * Round 354's heartbeat split settled where 114 to 144 seconds of
	 * staging went: 4 to 5 s inside charsiu_npu_add and ALL THE REST in
	 * npu_tensor_build. int8 never noticed because "bits == 4 &&" short
	 * circuits before the call, which is also why it looked like an int4
	 * hardware or layout problem for two rounds. It was 1.24 billion
	 * getenv calls.
	 */
	const int w4sym = charsiu_env_flag("CHARSIU_NPU_W4_SYM", 0);
	const int w4clip = charsiu_env_flag("CHARSIU_NPU_W4_CLIP", 0);
	const int rms = charsiu_env_flag("CHARSIU_NPU_RMS", 0);
	const int midrise = midrise_grid();
	uint64_t ngrp;
	float qmax = bits == 4 ? 7.0f : 127.0f;

	if (grp == 0 || grp > k)
		grp = k;
	/*
	 * A PARTIAL LAST GROUP IS QUANTISED HERE AND CONSUMED AS THOUGH IT
	 * DID NOT EXIST. npudev's tensor_grouped() requires k % kgroup == 0, so
	 * a tensor with a remainder is treated as UNGROUPED and its scales are
	 * read as scale[row] -- but this had already written them as
	 * scale[row * ngrp + group]. Every row then gets some other row's
	 * scale.
	 *
	 * It never showed up because every llama dimension is a power of two
	 * and divides the 1024 slice exactly. Qwen2.5-1.5B is n_embd 1536 and
	 * n_ff 8960, neither of which does, and on the board it decoded
	 * "otasiculoshci.syič希opol staticollect..." while the same file on the
	 * CPU answered properly.
	 *
	 * One scale a row is what the consumer will apply, so it is what gets
	 * written. Coarser for these shapes, and correct.
	 */
	/*
	 * A GROUP WIDTH THE TENSOR CAN ACTUALLY USE, instead of none at all.
	 *
	 * The fallback below is correct and coarse: a K the requested width
	 * does not divide gets ONE scale for the whole row. Round 415 counted
	 * what that costs -- five of the eight models in the zoo have tensors
	 * on that path at the shipping width, and gemma-3-1b has ALL of them
	 * there, which is 108.7063 against 79.2824 at a width its K does
	 * divide.
	 *
	 * Nothing requires the width to be the same for every tensor. The
	 * hardware's rule is that one dispatch cannot cover K wider than one
	 * group, because it sums a whole slice before any scale is applied --
	 * so a tensor needs its slices inside its OWN group, and that is all.
	 * With this on, a tensor whose K misses the requested width takes the
	 * widest divisor of its K that is narrower than the width, and
	 * npudev slices it at that instead of at KMAX.
	 *
	 * Off by default. It changes the weights, so it changes the text, and
	 * it costs slices: the widest divisor can be much narrower than the
	 * width asked for, and a narrower group is more dispatches. Round 415
	 * has the board's side of that trade and it runs from +3% to -12% of
	 * decode depending on the model.
	 */
	if (charsiu_env_flag("CHARSIU_NPU_W4_GROUP_FIT", 0) && k > 1) {
		/*
		 * The widest PROPER divisor of k that is no wider than the
		 * width asked for. Proper matters: a group exactly as wide as
		 * K is refused downstream by kgroup < k, so a tensor whose K
		 * equals the width -- Qwen3-0.6B's 1024 wide ones, gemma-3-1b's
		 * o_proj -- is on the per-row path today even though its K
		 * divides the width perfectly.
		 */
		uint64_t d = grp < k ? grp : k - 1;

		while (d > 1 && (k % d))
			d--;
		if (d > 1)
			grp = d;
	}
	/*
	 * CHARSIU_NPU_W4_GROUP_TAIL=1 (default 0, int4 only): keep the width
	 * and let the LAST group be short, instead of one scale for the whole
	 * row. Qwen3-4B is n_embd 2560 and n_ff 9728: at width 1024 six of its
	 * seven projections and the head would otherwise be one scale a row,
	 * and the RK3588 int4 arm refuses a row-wide group that spans more
	 * than one K slice, so they would all run on the CPU.
	 *
	 * Who can read it: npu_matvec (the desk reference) and the RK3588
	 * backend, whose last K slice is short and carries its own step
	 * (scale[row * ceil(k / grp) + slice]). The RK3576 consumer cannot:
	 * tensor_grouped() wants k % kgroup == 0, and npudev sends such a
	 * tensor to the CPU and says so rather than read its scales as one a
	 * row. In the weight cache key as bit 60.
	 */
	if (k % grp &&
	    !(bits == 4 && charsiu_env_flag("CHARSIU_NPU_W4_GROUP_TAIL", 0)))
		grp = k;
	/*
	 * AND THE SAME DISAGREEMENT AGAIN, ON THE OTHER SIDE OF bits.
	 *
	 * tensor_grouped() also requires g->w4. So an INT8 tensor whose k
	 * divides the group exactly walks past the remainder collapse above,
	 * gets its scales written as scale[row * ngrp + group], and is then
	 * read by a consumer that takes scale[row] -- the identical fault the
	 * comment above describes, in the one case that comment's condition
	 * cannot see.
	 *
	 * It is not hypothetical. Every board round exports
	 * CHARSIU_NPU_W4_GROUP=1024 whatever the format, so the accidental
	 * w8a8 arm of round 428 measured ppl 272369 against int4's 75.17 and
	 * was written down as "the int8 path emits noise". The int8 path is
	 * fine; it was being handed scales in a layout it does not read.
	 *
	 * One scale a row is what the int8 consumer applies, so it is what
	 * gets written -- and at eight bits it costs nothing. Host, qwen3,
	 * 200 tokens, CPU reference: group 1024 44.81, one scale a row 43.66.
	 * The row is not worse, it is very slightly BETTER, because eight bits
	 * spans a row's spread on its own and the finer scales only add their
	 * own rounding. Four bits is the opposite -- 91.66 grouped against
	 * 114.22 a row -- which is why the group exists at all.
	 */
	if (bits != 4)
		grp = k;
	ngrp = (k + grp - 1) / grp;

	/*
	 * THE k FACTOR, and why it is free.
	 *
	 * charsiu reads the RAW int32 accumulator (acc_out), so the hardware's
	 * per channel multiplier is not in the path at all: the dequantise
	 * happens on the CPU. The only real constraint is that one job's
	 * accumulator sums all of K under one scale a channel.
	 *
	 * But a factor that depends on k ALONE cancels inside the product. Put
	 * c_k into the weights as a divide and into the activation as a
	 * multiply and the accumulator is unchanged, while the weights lose
	 * whatever part of their spread across k is common to every channel --
	 * which is the part one scale a row cannot cover. That is the AWQ and
	 * SmoothQuant trick, and here it costs one multiply a k on a vector of
	 * 2048 and nothing on the hardware.
	 *
	 * CHARSIU_NPU_AWQ is the exponent, 0 for off. 0.5 is the usual square
	 * root balance and is what this tree used from the day the factor was
	 * written; it is NOT the best value here.
	 *
	 * THE EXPONENT WAS NEVER SWEPT. Every earlier experiment pinned it
	 * at 0.5 and moved the clamp instead. Swept with the clamp held at the
	 * default OF THE DAY, 2.0 -- qwen3, host CPU reference, 500 tokens --
	 * it is a clean single minimum and 0.5 is on the wrong side of it:
	 *
	 *   alpha  0.25   0.30   0.35   0.40   0.45   0.50
	 *   ppl   68.86  65.84  65.12  68.02  75.52  76.36
	 *
	 * 65.12 against 76.36 is 14.7%, and the same ordering holds on the
	 * shorter corpus at 200 tokens (68.07 against 73.77).
	 *
	 * THE MINIMUM IS PER MODEL. Llama-3.2-1B, its own calibration, same
	 * corpus and length: off 52.34, then
	 *
	 *   alpha  0.20   0.25   0.30   0.35   0.40   0.50   0.65
	 *   ppl   43.86  46.98  52.55  50.58  52.95  68.26  92.42
	 *
	 * so its minimum is 0.20 and at 0.5 AWQ is WORSE THAN OFF. Sweep it
	 * per model; what both models agree on is only that 0.5 is past the
	 * minimum.
	 *
	 * "WORSE THAN OFF AT 0.5" IS AN ARTEFACT OF THE CLAMP, and so is
	 * every number in the two grids above: the clamp binds from alpha 0.10
	 * upward at the 2.0 they were measured through, so they are the
	 * exponent and the bound together. With it truly inert -- hi >= 31.6,
	 * which is 1000^0.5 -- Llama's 0.50 reads 37.6820 against 41.5289 off:
	 * BETTER than off, not worse. (At the shipped 6.0 it reads 41.4979,
	 * level with off, because 6.0 still binds at that exponent -- which is
	 * the whole trap: a bound cannot be tested while it is present.) The
	 * default
	 * moved to 6.0 on 2026-09-10 for exactly this; see the clamp's own
	 * comment below. What survives unchanged is that 0.5 is past the
	 * minimum, which is 0.20 to 0.25 on both models.
	 *
	 * "ITS MINIMUM IS 0.20" WAS THE FLOOR OF THAT GRID. Swept downward
	 * on tests/corpus at 300 tokens, Llama reads off 41.5289, 0.10
	 * 33.7566, 0.15 32.5094, 0.20 35.2041 -- and qwen3's row at the same
	 * length is NOT monotone, with a band from 0.12 to 0.15 that is worse
	 * than either side and reproduces on a second, independent passage.
	 * So the curve has more than one local extremum, a coarse grid cannot
	 * be interpolated, and the good region is what is established rather
	 * than a point inside it. the lab notebook (git history) has the tables.
	 */
	double alpha = getenv("CHARSIU_NPU_AWQ")
		? atof(getenv("CHARSIU_NPU_AWQ")) : 0.0;

	/*
	 * CHARSIU_NPU_AWQ_LAYERS restricts the factor to a range of blocks,
	 * "0-2" or "4". The vendor spends its own calibration almost entirely
	 * on the first three: rho = 15 * scale / (max - min), read out of the
	 * scale arrays in its .rkllm, runs 1.5 to 22.3 on layers 0 to 2 of
	 * Llama-3.2-1B and sits within a few percent of 1 on 3 to 15
	 * (tools/rkllm_scales.py rho). AWQ costs decode -- a tensor carrying a
	 * factor cannot share a packed input, so grouped q/k/v drop to single
	 * calls -- so WHERE it can be switched off is worth a knob.
	 *
	 * THAT DECODE COST IS NOW OPTIONAL. q, k and v of one layer read the
	 * same normed input and therefore carry the SAME factor, so the group
	 * can share after all; CHARSIU_NPU_AWQ_SHARE=1 lets it, guarded by the
	 * factor's hash so a group whose factors differ still refuses aloud.
	 * On the board it gives identical tokens and 13.92 -> 14.33 tok/s. It
	 * is off by default because the guard is younger than the path.
	 *
	 * UNSET OR EMPTY MEANS EVERY LAYER, which is what AWQ did before
	 * this existed. A range this cannot parse must not quietly turn the
	 * method off: the arm that says "AWQ on" would then be the arm with
	 * AWQ off, and this tree has already run four of those.
	 *
	 * A tensor with no "blk.<n>." in its name is not a layer and is never
	 * restricted by this.
	 */
	{
		const char *lr = getenv("CHARSIU_NPU_AWQ_LAYERS");

		if (alpha != 0.0 && lr && *lr && strstr(w->name, "blk.") &&
		    !layer_in_range(lr, w->name))
			alpha = 0.0;
	}
	/*
	 * CHARSIU_NPU_AWQ_ONLY restricts the factor to tensors whose name
	 * CONTAINS a substring -- "ffn_down", "attn", "ffn" -- which is the
	 * other axis the LAYERS knob does not cover.
	 *
	 * IT IS A PROBE FOR ONE QUESTION AND THE QUESTION IS WORTH SAYING.
	 * The exponent's ppl curve has a BAND where it is worse than on either
	 * side (qwen3, 0.12 to 0.15, reproduced on two independent passages),
	 * and the band is an ordinary local maximum of a continuous curve: AWQ
	 * protects salient channels and spreads the row's dynamic range, and
	 * the sum of two competing smooth effects can have more than one local
	 * extremum. If every TENSOR has its own trade point, then one global
	 * alpha is a compromise and the global curve is a sum of per-tensor
	 * curves whose optima sit in different places -- which is exactly how
	 * a global value lands in a region bad for many tensors at once.
	 *
	 * The vendor chooses alpha PER TENSOR: 0.00 to 0.40, typically 0.03
	 * to 0.15, read out of its own .rkllm. This knob is how a desk asks
	 * whether the optima really do differ by tensor kind before anybody
	 * writes a per-tensor search.
	 *
	 * UNSET OR EMPTY MEANS EVERY TENSOR, the same rule the LAYERS knob
	 * has and for the same reason: a filter this cannot satisfy must not
	 * quietly turn the method off, or the arm that says "AWQ on" is the
	 * arm with AWQ off.
	 */
	{
		const char *on = getenv("CHARSIU_NPU_AWQ_ONLY");

		if (alpha != 0.0 && on && *on && !strstr(w->name, on))
			alpha = 0.0;
	}
	/*
	 * CHARSIU_NPU_AWQ_MAP gives the exponent PER TENSOR KIND:
	 *
	 *   "ffn_down=0.10,attn_v=0.25,attn_q=0.40,attn_k=0"
	 *
	 * substring=alpha, comma separated, FIRST MATCH WINS, and a tensor no
	 * entry matches keeps whatever CHARSIU_NPU_AWQ said. An entry of 0
	 * turns the method off for that kind, which is a setting one kind
	 * actually wants.
	 *
	 * IT EXISTS BECAUSE THE PER-KIND TABLE CANNOT BE ASSEMBLED FROM ITS
	 * OWN ROWS. Sweeping CHARSIU_NPU_AWQ_ONLY one kind at a time measures
	 * each kind AGAINST AWQ-OFF EVERYWHERE ELSE, and the best cell of each
	 * row is not the best combination -- the tensors compose. The table
	 * says the optima differ (qwen3: 0.05 for attn_output, 0.10 for
	 * ffn_down, 0.15 for ffn_up, 0.25 for attn_v and ffn_gate, 0.40 for
	 * attn_q, and attn_k never wins at all); this is what turns that into
	 * something that can be run and scored.
	 *
	 * And it is the shape the vendor ships: alpha per tensor, 0.00 to
	 * 0.40, typically 0.03 to 0.15, read out of its own .rkllm.
	 *
	 * FIRST MATCH WINS, so order the entries most specific first.
	 * "attn_q" before "attn" -- otherwise "attn" swallows all four.
	 *
	 * A MALFORMED ENTRY MUST NOT QUIETLY MEAN OFF. atof of nonsense
	 * returns 0.0, which would silently disable AWQ for that kind and make
	 * "AWQ on" the arm with AWQ off -- this tree has run four of those. An
	 * entry with no '=' is skipped rather than parsed.
	 */
	{
		const char *m = getenv("CHARSIU_NPU_AWQ_MAP");

		while (m && *m) {
			const char *eq = strchr(m, '=');
			const char *end = strchr(m, ',');
			size_t klen;

			if (!end)
				end = m + strlen(m);
			if (!eq || eq > end) {         /* no '=' in this entry */
				m = *end ? end + 1 : end;
				continue;
			}
			klen = (size_t)(eq - m);
			if (klen && klen < 64) {
				char key[64];

				memcpy(key, m, klen);
				key[klen] = '\0';
				if (strstr(w->name, key)) {
					alpha = atof(eq + 1);
					break;         /* first match wins */
				}
			}
			m = *end ? end + 1 : end;
		}
	}

	/*
	 * AND IT IS A FOUR BIT METHOD, ON A PATH THAT CANNOT SAY SO.
	 *
	 * The factor only cancels because the weights are divided by it and the
	 * activation is multiplied by it. charsiu_npu_matvec does that multiply
	 * on the w4a16 path, where the activation is a float it can scale
	 * before packing. The int8 path packs a->q1, one absmax quantisation of
	 * the whole vector, and there is nowhere in it for a per column factor
	 * -- so the divide happens, the multiply does not, and the factor does
	 * not cancel. Board, qwen3, 600 tokens: int8 27.07, int8 with AWQ
	 * 2162.73. Wrong numbers, not an error.
	 *
	 * Refusing loses nothing measurable. AWQ exists to protect a small
	 * dynamic range and eight bits does not have that problem: on the host
	 * CPU reference, which DOES apply the multiply at eight bits, AWQ makes
	 * int8 slightly worse -- 43.66 off against 44.76 on. So the method is
	 * declined for anything but four bits and says so once.
	 */
	if (alpha != 0.0 && bits != 4) {
		static int said;

		if (!said++)
			fprintf(stderr, "charsiu: CHARSIU_NPU_AWQ is a four bit "
				"method and these weights are %u bit -- "
				"ignoring it. It measured worse at eight bits "
				"even where it is applied correctly.\n", bits);
		alpha = 0.0;
	}

	memset(t, 0, sizeof(*t));
	snprintf(t->name, sizeof(t->name), "%s", w->name);
	t->n = n;
	t->k = k;
	t->src = w;
	t->kgroup = grp;
	/* the width is this tensor's, decided by its own bits */
	t->packed = (bits == 4);
	/*
	 * HERE AND NOT WITH grp ABOVE: the memset a few lines up clears every
	 * field, and the first version of CHARSIU_NPU_ROT set t->rot before it,
	 * so the weights were never rotated and the arm read equal to the
	 * control to the last digit.
	 */
	t->rot = bits == 4 ? rot_block(k, grp) : 0;
	t->q = malloc((size_t)n * npu_q_stride_t(t));
	if (t->q)
		charsiu_hostq_count((long long)((size_t)n * npu_q_stride_t(t)));
	t->scale = malloc((size_t)n * ngrp * sizeof(float));
	t->wsum = malloc((size_t)n * sizeof(int32_t));
	row = malloc((size_t)k * sizeof(float));
	if (!t->q || !t->scale || !t->wsum || !row) {
		/*
		 * SAY WHICH TENSOR AND HOW MUCH. This returns -1 into a
		 * caller that returns NULL into a matvec that quietly runs on
		 * the CPU, so a tensor whose quantised copy would not fit
		 * looked exactly like a tensor nobody had asked to route.
		 *
		 * AND THE FIGURE IS THE REAL ONE NOW. The copy used to be one
		 * BYTE a weight whatever the bit width, so gemma3's 262144 by
		 * 1152 output head asked for 302 MB even at four bits and this
		 * line said so, while npudev's own weight_mb for the same tensor
		 * said 151. It is 151 in both places now.
		 *
		 * WHICH DOES NOT MEAN THE HEAD IS ROUTED. It is refused by the
		 * maxn gate in charsiu_pool_get long before this, and that is
		 * still 44% of a gemma token on the CPU -- this line is only
		 * about what the message claims when the malloc is what fails.
		 */
		fprintf(stderr, "charsiu: %s stays on the CPU -- its %llu x %llu "
			"quantised copy needs %.0f MB and would not allocate\n",
			w->name, (unsigned long long)n, (unsigned long long)k,
			(double)((size_t)n * npu_q_stride_t(t)) / 1e6);
		free(row);
		npu_tensor_free(t);
		return -1;
	}

	/*
	 * THE CACHE IS SKIPPED WHEN SOMETHING OUTSIDE ITS KEY DECIDES THE
	 * WEIGHTS. AWQ folds a per k factor into them and keeps it in
	 * t->kscale, which is not in the record, so it still stays out.
	 *
	 * CHARSIU_NPU_W4_ACLIP and a group carrying CHARSIU_W4_FILE are IN the
	 * key now (wcache_variant): the statistics file's content, the search's
	 * settings and the sidecar's sample hash go into the header's stamp, so
	 * a cache written under one of them is read back only under the same
	 * one. That is what makes ACLIP's search, 78 s of staging on the board,
	 * a once per model cost. A one scale a row sidecar (the first format)
	 * changes the tensor's group, which the record cannot say, and stays
	 * uncached.
	 */
	const int cacheable = alpha == 0.0 && wcache_variant_ok();

	if (cacheable) {
		wcache_setup(bits, grp);
		if (wcache_read(t, w->name)) {
			wcache_hits++;
			free(row);
			return 0;
		}
	}

	if (alpha != 0.0) {
		const char *sg = getenv("CHARSIU_NPU_AWQ_SIGN");
		double awq_sign = sg && *sg == '+' ? 1.0 : -1.0;
		double *col = calloc(k, sizeof(*col));
		double gm = 0.0;
		const char *sf = getenv("CHARSIU_AWQ_STATS");
		int got = 0;

		if (!col) { free(row); npu_tensor_free(t); return -1; }
		if (sf) {
			FILE *f = fopen(sf, "rb");
			char nm[80];
			uint64_t kk;

			while (f && fread(nm, 1, sizeof(nm), f) == sizeof(nm)
			       && fread(&kk, sizeof(kk), 1, f) == 1) {
				if (!strcmp(nm, w->name) && kk == k) {
					got = fread(col, sizeof(*col), k, f) == k;
					break;
				}
				fseek(f, (long)(kk * sizeof(double)), SEEK_CUR);
			}
			if (f)
				fclose(f);
		}
		if (!got) {
			/*
			 * AND THIS FALLBACK IS THE REFUTED VARIANT, SAID OUT
			 * LOUD. The column means of |w| are what the first
			 * version of AWQ used here, and the note further down
			 * records why they are wrong: the weights worth
			 * protecting are the ones multiplying LARGE
			 * ACTIVATIONS, which the weights cannot know. Reaching
			 * this quietly is how "AWQ does not work" gets
			 * concluded from measuring something else.
			 */
			static int said;

			/*
			 * AND IT IS WORSE THAN NOT RUNNING AWQ AT ALL, so
			 * warning was not enough. Llama-3.2-1B, host CPU
			 * reference, 300 tokens:
			 *
			 *   AWQ off                        41.53
			 *   AWQ 0.20 with statistics       35.20   -15.2%
			 *   AWQ 0.20 with NO statistics    58.35   +40.5%
			 *
			 * Declining costs the caller nothing they had -- it
			 * lands them on the 41.53 they would have had anyway --
			 * and the fallback costs them 40%. So it declines, and
			 * CHARSIU_NPU_AWQ_WEIGHTMEANS=1 keeps the refuted
			 * variant reachable for anyone who wants it as a
			 * control, which is the only thing it is good for.
			 */
			if (!charsiu_env_flag("CHARSIU_NPU_AWQ_WEIGHTMEANS", 0)) {
				if (!said) {
					said = 1;
					fprintf(stderr,
						"charsiu: AWQ is on but no "
						"activation statistics were "
						"found (first: %s) -- DECLINING "
						"it. The fallback measured 40%% "
						"WORSE than leaving AWQ off. "
						"Record them with "
						"CHARSIU_CALIB=<file>, then "
						"point CHARSIU_AWQ_STATS at it "
						"or leave it beside the gguf as "
						"<model>.gguf.awq.\n", w->name);
				}
				free(col);
				alpha = 0.0;
			} else {
				if (!said) {
					said = 1;
					fprintf(stderr,
						"charsiu: AWQ from the column "
						"means of the WEIGHTS, which "
						"measured 40%% worse than off. "
						"This is a control, not a "
						"setting.\n");
				}
				for (uint64_t r = 0; r < n; r++) {
					gguf_row_f32(w, r, row);
					for (uint64_t i = 0; i < k; i++)
						col[i] += fabs((double)row[i]);
				}
			}
		}
		if (alpha == 0.0)
			goto no_awq;
		t->kscale = malloc((size_t)k * sizeof(float));
		if (!t->kscale) { free(col); free(row); npu_tensor_free(t); return -1; }
		/*
		 * FLOOR THE STATISTIC AND CLAMP THE FACTOR. The first version
		 * did neither and produced KL of 8 to 12, which is not a method
		 * failing, it is a divide by nearly zero: a k whose mean |x| is
		 * tiny gets a tiny factor, the weights of that column are
		 * divided by it, and every one of them clips to the rail. The
		 * floor is relative to the mean so it scales with the tensor,
		 * and the clamp is what AWQ does for the same reason.
		 */
		{
			double mean = 0.0;
			const char *fl = getenv("CHARSIU_NPU_AWQ_FLOOR");
			double awq_floor = fl && *fl ? atof(fl) : 1e-3;

			/* A FLOOR OF 0 OR LESS IS NOT "no floor", IT IS A
			 * DIVIDE BY NEARLY ZERO -- the fault this exists to
			 * prevent. An unusable value keeps the default rather
			 * than silently disabling the guard. */
			if (!(awq_floor > 0.0) || awq_floor >= 1.0)
				awq_floor = 1e-3;
			for (uint64_t i = 0; i < k; i++)
				mean += col[i];
			mean /= (double)n * (double)k;
			/*
			 * THE FLOOR IS THE OTHER BOUND ON THE FACTOR, AND IT
			 * IS THE ONE NOBODY HAS EVER SWEPT.
			 *
			 * Flooring the statistic at `floor * mean` bounds the
			 * factor at (1/floor)^alpha, whatever the data does --
			 * so at the shipped 1e-3 the factor can never exceed
			 * 1000^alpha: 2.82 at alpha 0.15, 5.62 at 0.25.
			 *
			 * That is measurable two ways and they agree. Widen
			 * CHARSIU_NPU_AWQ_CLAMP and the perplexity STOPS MOVING
			 * once hi passes the bound, because the clamp is no
			 * longer the tighter of the two: Llama at alpha 0.15
			 * saturates at hi = 3.0, and 1000^0.15 is 2.82. Computed
			 * straight off the statistics file, the largest factor
			 * in that model is 2.806.
			 *
			 * AND IT IS THE FLOOR THAT BINDS, NOT THE DATA. Llama
			 * and Qwen3 have the SAME maximum factor at the same
			 * alpha -- 2.806 against 2.784 at 0.15, 5.581 against
			 * 5.508 at 0.25 -- because both are pinned here rather
			 * than by their own activations. So "the clamp behaves
			 * differently on the two models" was never true; they
			 * were being measured at different alphas.
			 *
			 * The clamp only does anything while hi < (1/floor)^
			 * alpha. Above that it is inert and the floor is the
			 * whole bound.
			 */
			for (uint64_t i = 0; i < k; i++) {
				double v = col[i] / (double)n;

				if (v < awq_floor * mean)
					v = awq_floor * mean;
				/*
				 * NEGATIVE, AND THAT IS THE WHOLE METHOD.
				 *
				 * quant_rows DIVIDES the weights by this factor
				 * and the activation is MULTIPLIED by it, so
				 * W' = W/f and x' = x*f. AWQ asks for the other
				 * one: W' = W*s with s = (mean|x|)^alpha, which
				 * PROTECTS the columns that meet large
				 * activations by giving them more of the int4
				 * grid. With a positive exponent this file
				 * shrinks exactly those columns instead.
				 *
				 * f = 1/s, so the exponent is -alpha.
				 * CHARSIU_NPU_AWQ_SIGN=+ restores the old sense
				 * as the control.
				 */
				col[i] = pow(v, awq_sign * alpha);
				gm += log(col[i]);
			}
		}
		gm = exp(gm / (double)k);            /* keep the mean factor at 1 */
		{
		/*
		 * THE CLAMP IS 64x WIDE AND THAT IS THE SUSPECT.
		 *
		 * The factor divides the weights: a k with f = 0.125 has its
		 * column multiplied by EIGHT before rounding. One such column
		 * sets vmax for the whole row, so the int4 step for every other
		 * weight in it goes eight times coarser -- which is the shape
		 * of a collapse, not of a trade.
		 *
		 * Measured with the clamp as it was, qwen3, 200 tokens, on the
		 * CPU reference where no hardware is involved:
		 *
		 *   AWQ off                         114.22
		 *   AWQ 0.5, clamp [0.125, 8]  7252312.56
		 *
		 * Published AWQ keeps the factor near 1 -- the point is to
		 * protect a few salient channels, not to rescale the tensor.
		 * CHARSIU_NPU_AWQ_CLAMP sets the bound, 2.0 when this was
		 * written, so the factor lived in [0.5, 2].
		 */
		/*
		 * THE DEFAULT MOVED 2.0 -> 6.0 ON 2026-09-10, AND EVERY AWQ
		 * NUMBER RECORDED BEFORE THAT DATE WAS MEASURED AT 2.0.
		 * `CHARSIU_NPU_AWQ_CLAMP=2.0` reproduces all of them exactly.
		 *
		 * 2.0 was not a safety choice, it was a bound an order of
		 * magnitude tighter than the safety it was justified by. The
		 * factor already has a second bound -- the statistic is floored
		 * at awq_floor * mean, capping it at (1/floor)^alpha -- and the
		 * clamp only acts while it is the tighter of the two. At 2.0
		 * that is from alpha 0.10 UPWARD, so it was binding across the
		 * whole useful range and taking a third of the method with it.
		 *
		 * 6.0 is inert wherever the exponent is usable and still bounds
		 * above it, because 1000^0.25 = 5.62. Llama-3.2-1B, host CPU
		 * reference, tests/corpus/long.txt, AWQ off = 41.5289:
		 *
		 *   alpha    hi=2.0    hi=6.0    hi=64     1000^alpha
		 *   0.20    35.2041   28.0368   28.0368     4.0   inert
		 *   0.25    38.3471   28.3271   28.3271     5.6   inert
		 *   0.35    42.3752   30.7736   29.9920    11.2
		 *   0.50    50.7341   41.4979   37.6820    31.6
		 *   0.65    72.1690   94.5806   79.7978    89.1
		 *
		 * At the recommended exponent that is 35.20 -> 28.04, and
		 * against AWQ off the method goes from -15% to -32%.
		 *
		 * The one row 2.0 wins is 0.65, where every arm is unusable
		 * -- off is 41.5289 and the best of the three is 72.17. A
		 * default should not be chosen on the behaviour of a setting
		 * nobody should reach.
		 *
		 * AND THE CLAMP IS NON-MONOTONE UP THERE: at 0.65, hi=6.0 is
		 * worse than hi=2.0 AND worse than not clamping. Noted, not
		 * explained, and off the map.
		 */
		const char *cl = getenv("CHARSIU_NPU_AWQ_CLAMP");
		double hi = cl && *cl ? atof(cl) : 6.0;
		double lo = hi > 0.0 ? 1.0 / hi : 0.5;

		for (uint64_t i = 0; i < k; i++) {
			double f = col[i] / gm;

			if (f < lo) f = lo;
			if (f > hi) f = hi;
			t->kscale[i] = (float)f;
		}
		/*
		 * A hash of the factor, so charsiu_npu_matvec_group can ask
		 * "is this the same factor?" in one comparison. q, k and v
		 * read one activation and so are handed byte-identical
		 * statistics, which makes their factors byte-identical too --
		 * checked on this model's own calibration file, all sixteen
		 * layers, and the same for gate against up.
		 */
		t->kshash = 1469598103934665603ull;
		for (uint64_t i = 0; i < k; i++) {
			uint32_t b;

			memcpy(&b, &t->kscale[i], sizeof(b));
			t->kshash = (t->kshash ^ b) * 1099511628211ull;
		}
		}
		free(col);
	}
no_awq:

	{
		struct qrows c = { t, w, k, ngrp, grp, bits, qmax,
				   w4sym, w4clip, rms, midrise,
				   npu_q_stride_t(t), t->packed, 0.0, 0.0,
				   NULL, NULL, 0, 0, 0.0, NULL };
		double *ah = NULL;
		float *dtab = NULL;
		int dump = 0;

		/*
		 * CHARSIU_NPU_W4_ACLIP=<calib>.sq: choose each int4 group's step
		 * to minimise the OUTPUT error under the calibration
		 * activations, E[(W x - Q(W) x)^2], rather than the weight
		 * error CHARSIU_NPU_W4_CLIP minimised (which made KL worse).
		 * Same storage, same hardware, one scale a group as before:
		 * only the value of the scale changes. =1 runs the same search
		 * with every h_i = 1, the weight-space control.
		 */
		const char *ac = aclip_env();

		/*
		 * NOT ON A ROTATED ROW, unless =1. The statistics are E[x*x]
		 * and E[x] per input channel in the model's own basis, and a
		 * table's steps were searched on unrotated rows; under
		 * CHARSIU_NPU_ROT the row and the activation are H w and H x,
		 * whose diagonal moments need the full covariance, which the
		 * file does not hold. =1 weighs every coordinate the same and
		 * means the same thing in either basis. A statistics file
		 * recorded under ROT=B (npu_calib_note then sees H x) is in the
		 * right basis: CHARSIU_NPU_W4_ACLIP_ROT=B says so, and is
		 * honoured only for tensors rotated in blocks of B.
		 */
		if (bits == 4 && ac && t->rot && strcmp(ac, "1") &&
		    (!getenv("CHARSIU_NPU_W4_ACLIP_ROT") ||
		     strtoul(getenv("CHARSIU_NPU_W4_ACLIP_ROT"), NULL, 10)
			     != t->rot)) {
			static int said_rot;

			if (!said_rot) {
				said_rot = 1;
				fprintf(stderr, "charsiu: CHARSIU_NPU_W4_ACLIP "
					"statistics and tables are in the "
					"unrotated basis; under CHARSIU_NPU_ROT "
					"only =1 is used, the rest keep the "
					"plain scale\n");
			}
			ac = NULL;
		}
		if (bits == 4 && ac && !w4sym && !midrise) {
			int amean = charsiu_env_flag("CHARSIU_NPU_W4_ACLIP_MEAN",
						     0);
			int got = 0;

			ah = calloc(2 * k, sizeof(*ah));
			if (ah && !strcmp(ac, "1")) {
				for (uint64_t i = 0; i < k; i++)
					ah[i] = 1.0;
				amean = 0;
				got = 1;
			} else if (ah) {
				FILE *f = fopen(ac, "rb");
				char nm[80];
				uint64_t kk;

				if (aclip_is_table(f)) {
					/* a shipped table: the steps, no
					 * search (ACLIP_TABLE_MAGIC) */
					if (!t->kscale)
						dtab = aclip_table_read(
							f, w->name, n, k, grp,
							ngrp);
					got = dtab != NULL;
				} else {
					while (f && fread(nm, 1, sizeof(nm), f)
						== sizeof(nm)
					       && fread(&kk, sizeof(kk), 1, f)
						== 1) {
						if (!strcmp(nm, w->name)
						    && kk == k) {
							got = fread(ah,
								sizeof(*ah),
								2 * k, f)
							      == 2 * k;
							break;
						}
						fseek(f, (long)(2 * kk
							* sizeof(double)),
						      SEEK_CUR);
					}
				}
				if (f)
					fclose(f);
			}
			if (got && dtab) {
				c.dtab = dtab;
			} else if (got) {
				if (t->kscale)
					for (uint64_t i = 0; i < k; i++) {
						ah[i] *= (double)t->kscale[i]
						       * t->kscale[i];
						ah[k + i] *= t->kscale[i];
					}
				c.h = ah;
				c.mu = amean ? ah + k : NULL;
				c.acn = getenv("CHARSIU_NPU_W4_ACLIP_N")
					? atoi(getenv("CHARSIU_NPU_W4_ACLIP_N"))
					: 20;
				c.astep = getenv("CHARSIU_NPU_W4_ACLIP_STEP")
					? atof(getenv(
					    "CHARSIU_NPU_W4_ACLIP_STEP"))
					: 0.025;
				c.als = getenv("CHARSIU_NPU_W4_ACLIP_LS")
					? atoi(getenv("CHARSIU_NPU_W4_ACLIP_LS"))
					: 0;
				dump = !t->kscale;
			} else {
				static int said;

				if (!said) {
					said = 1;
					fprintf(stderr, "charsiu: "
						"CHARSIU_NPU_W4_ACLIP has no "
						"steps or statistics for %s "
						"at group %llu (first miss); "
						"that tensor keeps the plain "
						"scale\n", w->name,
						(unsigned long long)grp);
				}
			}
		}

		/* the diagnostic is the only thing that crosses rows */
		if (rms)
			quant_rows(&c, 0, n);
		else
			charsiu_parallel_for(quant_rows, &c, n);
		se = c.se;
		sw = c.sw;
		if (dump)
			aclip_table_dump(t, w->name, n, k, grp, ngrp);
		if (dump)
			i8gain_dump(t, w, n, k, grp, ngrp, ah);
		free(ah);
		free(dtab);
	}

	/*
	 * CHARSIU_W4_FILE replaces what was just computed with weights prepared
	 * offline. Two formats.
	 *
	 * The first, which tools/gptq.py wrote in August, is one record a tensor:
	 * an 80 byte name, n and k as u64, then n*k signed bytes of nibble values
	 * and n floats of scale -- ONE SCALE A ROW, whatever group the tensor was
	 * built with.
	 *
	 * The second starts with the eight bytes W4G_MAGIC and carries the GROUP:
	 * a u32 length and that many bytes of free text (what the file was made
	 * from), then per tensor an 80 byte name, n, k and grp as u64, n*k signed
	 * bytes of codes and n*(k/grp) floats of scale in scale[row*ngrp+g]
	 * order, which is the layout quant_rows writes and npudev reads.
	 *
	 * A v2 record is taken ONLY IF ITS GROUP IS THE ONE THIS TENSOR WAS JUST
	 * BUILT WITH. The group decides how npudev slices K, so a file that
	 * agreed with the shape but not the group would change the dispatch,
	 * and the point of offline weights is that the board runs exactly the
	 * jobs it runs today with different numbers in them. It is also taken
	 * only at four bits and without AWQ: an INT8_LAYERS tensor has no use
	 * for nibbles, and an AWQ tensor keeps a k factor the file knows nothing
	 * about, so the codes would be divided by a factor nobody multiplies.
	 *
	 * Only the VALUES change; the shape, the wsum and everything downstream
	 * is recomputed here from them, so a bad file cannot quietly disagree
	 * with the rest of the pipeline. Everything is read into scratch first:
	 * a record that fails halfway leaves the built-in weights untouched,
	 * where the first version had already overwritten part of t->q.
	 */
	if (getenv("CHARSIU_W4_FILE")) {
		FILE *f = fopen(getenv("CHARSIU_W4_FILE"), "rb");
		char nm[80], magic[8];
		uint64_t fn, fk, fg;
		int got = 0, v2 = 0;
		const char *why = "not in the file";

		if (f && fread(magic, 1, sizeof(magic), f) == sizeof(magic) &&
		    !memcmp(magic, W4G_MAGIC, sizeof(magic))) {
			uint32_t tl;

			v2 = 1;
			if (fread(&tl, sizeof(tl), 1, f) != 1 ||
			    fseek(f, (long)tl, SEEK_CUR))
				why = "a v2 header that does not read";
		} else if (f) {
			rewind(f);
		}
		if (v2 && (bits != 4 || alpha != 0.0 || midrise)) {
			why = bits != 4 ? "an eight bit tensor"
			    : alpha != 0.0 ? "an AWQ tensor"
			    : "the midrise grid";
			fclose(f);
			f = NULL;
		}
		while (f && fread(nm, 1, sizeof(nm), f) == sizeof(nm)
		       && fread(&fn, sizeof(fn), 1, f) == 1
		       && fread(&fk, sizeof(fk), 1, f) == 1
		       && (!v2 || fread(&fg, sizeof(fg), 1, f) == 1)) {
			uint64_t fng = v2 ? (fg && fk % fg == 0 ? fk / fg : 0) : 1;

			if (!fng) {
				why = "a record with a group that does not divide k";
				break;
			}
			if (!strcmp(nm, w->name) && fn == n && fk == k) {
				if (v2 && fg != grp) {
					why = "a record at a different group";
					break;
				}
				if (v2)
					got = w4file_v2(f, t, n, k, fng);
				else
					got = w4file_codes(f, t, n, k)
					      && fread(t->scale, sizeof(float), n, f)
						      == n;
				if (!got)
					why = "a record that does not read";
				break;
			}
			fseek(f, (long)((size_t)fn * fk
					+ fn * fng * sizeof(float)), SEEK_CUR);
		}
		if (f)
			fclose(f);
		if (got) {
			const int pk = t->packed;
			const size_t stride = npu_q_stride_t(t);

			if (!v2)
				t->kgroup = k;       /* one scale a row */
			for (uint64_t r = 0; r < n; r++) {
				const int8_t *qr = t->q + r * stride;
				int32_t sum = 0;

				for (uint64_t i = 0; i < k; i++)
					sum += q_at(qr, i, pk);
				t->wsum[r] = sum;
			}
			w4file_loaded++;
			if (charsiu_env_flag("CHARSIU_W4_FILE_VERBOSE", 0))
				fprintf(stderr, "w4file: %s loaded\n", w->name);
		} else {
			w4file_missed++;
			fprintf(stderr, "w4file: %s NOT loaded (%s), "
				"using the built-in quantiser\n", w->name, why);
		}
	}

	/* AFTER the sidecar, so the record is what the tensor finally holds */
	if (cacheable)
		wcache_write(t, w->name);

	free(row);
	t->rms_rel = sw > 0.0 ? sqrt(se / sw) : 0.0;
	return 0;
}

size_t charsiu_hostq_bytes_live, charsiu_hostq_bytes_peak;

void charsiu_hostq_count(long long delta)
{
	size_t now = __atomic_add_fetch(&charsiu_hostq_bytes_live, (size_t)delta,
					__ATOMIC_RELAXED);

	if (delta > 0 && now > __atomic_load_n(&charsiu_hostq_bytes_peak, __ATOMIC_RELAXED))
		__atomic_store_n(&charsiu_hostq_bytes_peak, now, __ATOMIC_RELAXED);
}

/*
 * Give back the host copy of the codes of a tensor whose every channel the
 * device holds and nothing on the CPU reads. Its scales and weight sums stay
 * (the output step reads them); a CPU fallback for it takes the gguf weights
 * instead (llama.c, matvec_again). Only ever done under the memory budget.
 */
void npu_tensor_release_q(struct npu_tensor *t)
{
	if (!t || !t->q)
		return;
	/* the outlier split's float half reads the codes: keep them where
	 * they cannot be recomputed from the gguf (llama.c turns the split off
	 * for an int4 plan before it gets here). The RK3576's four bit
	 * device takes the activation in fp16 and has no float half */
	if (npu_osplit_on() && !npu_outlier_recomputable(t) &&
	    charsiu_soc(NULL, 0) != CHARSIU_SOC_RK3576)
		return;
	if (t->q_mapped) {
		/* page cache, not ours: nothing to count or free */
		t->q = NULL;
		t->q_mapped = 0;
		return;
	}
	charsiu_hostq_count(-(long long)((size_t)t->n * npu_q_stride_t(t)));
	free(t->q);
	t->q = NULL;
}

void npu_tensor_free(struct npu_tensor *t)
{
	if (!t)
		return;
	npu_tensor_release_q(t);
	free(t->scale);
	free(t->kscale);
	free(t->astat);
	free(t->asq);
	free(t->acov);
	free(t->xcal);
	free(t->wsum);
	free(t->ocol);
	memset(t, 0, sizeof(*t));
}

static int32_t idot(const int8_t *w, const int8_t *x, uint64_t n)
{
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	int32x4_t acc = vdupq_n_s32(0);
	uint64_t i = 0;
	int32_t s;

	for (; i + 16 <= n; i += 16) {
		int8x16_t a = vld1q_s8(w + i), b = vld1q_s8(x + i);

		acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(a),  vget_low_s8(b)));
		acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(a), vget_high_s8(b)));
	}
	s = vaddvq_s32(acc);
	for (; i < n; i++)
		s += (int32_t)w[i] * (int32_t)x[i];
	return s;
#else
	int32_t s = 0;

	for (uint64_t i = 0; i < n; i++)
		s += (int32_t)w[i] * (int32_t)x[i];
	return s;
#endif
}

/*
 * THE SAME DOT PRODUCT AGAINST A PACKED ROW: sum over [lo, lo+len) of
 * code(row, i) * x[i], with row and x both indexed by absolute column.
 *
 * THIS IS THE FALLBACK, WHICH IS THE ONE THAT HAS TO BE RIGHT. Everything
 * routed to the hardware can arrive back here at run time -- a width the batch
 * refuses, a buffer object that would not allocate, a job that timed out -- and
 * llama.c's matvec_again takes that path SILENTLY on purpose, because a run
 * that degrades to the CPU still finishes and still says which shape stopped
 * answering. Which means a reader one nibble out of step with q_put would not
 * raise anything. It would answer, in whole sentences, slightly wrong.
 *
 * THE VECTOR PATH READS BYTE i/2 AND TAKES ITS LOW NIBBLE AS COLUMN i, so it
 * only means that when the start is EVEN. Groups begin at multiples of
 * CHARSIU_NPU_W4_GROUP, which is 1024 on the board and even at every shape this
 * has ever run -- but an odd group size that divides an odd k starts a group on
 * an odd column: at k = 33 with groups of 11, columns 11 and 22 both do. One
 * scalar step first fixes the alignment. That is the same correction cpu_rows
 * in npudev carries, and it is there because the test caught it: 2.26 relative
 * at k = 34 with groups of 17, against 1e-6 everywhere else.
 */
static int32_t qdot(const int8_t *row, const int8_t *x, uint64_t lo,
		    uint64_t len)
{
	uint64_t i = lo, hi = lo + len;
	int32_t s = 0;

	if ((i & 1) && i < hi) {
		s += (int32_t)q_at(row, i, 1) * (int32_t)x[i];
		i++;
	}
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
	{
	int32x4_t acc = vdupq_n_s32(0);

	for (; i + 16 <= hi; i += 16) {
		uint8x8_t b = vld1_u8((const uint8_t *)row + (i >> 1));
		/*
		 * The low nibbles sign extended by a shift left into the top of
		 * the byte and an arithmetic shift back, the high nibbles by
		 * the arithmetic shift alone, then zipped back into column
		 * order -- val[0] is columns i..i+7 and val[1] is i+8..i+15.
		 * Same unpack as cpu_rows; this one accumulates in integers
		 * because the activation here is already the int8 q1 form.
		 */
		int8x8_t l = vshr_n_s8(vshl_n_s8(
			vreinterpret_s8_u8(vand_u8(b, vdup_n_u8(0x0f))), 4), 4);
		int8x8_t h = vshr_n_s8(vreinterpret_s8_u8(b), 4);
		int8x8x2_t z = vzip_s8(l, h);
		int8x16_t w = vcombine_s8(z.val[0], z.val[1]);
		int8x16_t v = vld1q_s8(x + i);

		/* |code| <= 8 and |x| <= 127, so the widening product is 1016
		 * at worst and int16 has room for it before the pairwise add */
		acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w),  vget_low_s8(v)));
		acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(w), vget_high_s8(v)));
	}
	s += vaddvq_s32(acc);
	}
#endif
	for (; i < hi; i++)
		s += (int32_t)q_at(row, i, 1) * (int32_t)x[i];
	return s;
}

/*
 * THE k FACTOR HAS TO COME FROM THE ACTIVATIONS, NOT THE WEIGHTS.
 *
 * The first version of this took the column means of |w| and it made the KL
 * worse. That is not AWQ: AWQ's whole claim is that the weights worth
 * protecting are the ones multiplying LARGE ACTIVATIONS, so the factor is built
 * from mean |x_k| over a calibration run. Measuring the wrong signal and
 * concluding the method does not work is the mistake, not the method.
 *
 * Two passes. CHARSIU_CALIB=<file> runs the model and writes the per tensor
 * mean |x_k|; CHARSIU_AWQ_STATS=<file> reads it back at build time.
 */
void npu_calib_note(struct npu_tensor *t, const struct charsiu_act *a)
{
	/*
	 * UNDER CHARSIU_NPU_ROT THE STATISTICS ARE OF H x, the activation the
	 * rotated weights actually meet, so a file recorded with ROT=B is in
	 * the basis an ACLIP search under ROT=B needs (see
	 * CHARSIU_NPU_W4_ACLIP_ROT). Without ROT, x as it is.
	 */
	const float *xf = a->f;
	float *rx = NULL;

	if (t->rot) {
		rx = malloc((size_t)t->k * sizeof(*rx));
		if (!rx)
			return;
		memcpy(rx, a->f, (size_t)t->k * sizeof(*rx));
		rot_apply(rx, t->k, t->rot);
		xf = rx;
	}
	if (!t->astat) {
		t->astat = calloc(t->k, sizeof(*t->astat));
		if (!t->astat) {
			free(rx);
			return;
		}
	}
	if (!t->asq)
		t->asq = calloc(4 * t->k, sizeof(*t->asq));
	/*
	 * And what the eight-bit arm would do to the same activation, through
	 * the quantiser it uses (charsiu_act_q1: one scale a call, so a call
	 * with one large channel rounds the small ones away): the mean square
	 * of that error is what an int8 tensor pays on the RK3576 and an int4
	 * one (fp16 activation) does not. Once as it is and once with the
	 * outlier split on, so a file says both whichever the device does.
	 */
	if (t->asq) {
		struct charsiu_act b;

		if (!charsiu_act_alloc(&b, (int)t->k)) {
			for (int sp = 0; sp < 2; sp++) {
				double *ae = t->asq + (2 + sp) * t->k;

				charsiu_act_set(&b, xf, (int)t->k);
				b.osplit = sp;
				b.npu_ok = 1;
				b.q1_valid = 0;
				charsiu_act_q1(&b);
				for (int j = 0; j < b.no; j++)
					ae[b.oi[j]] -= (double)b.ov[j] * b.ov[j];
				for (uint64_t i = 0; i < t->k; i++) {
					double e = xf[i] - (double)b.q1[i] * b.d1;

					ae[i] += e * e;
				}
			}
			charsiu_act_free(&b);
		}
	}
	for (uint64_t i = 0; i < t->k; i++) {
		double v = xf[i];

		t->astat[i] += fabs(v);
		if (t->asq) {
			t->asq[i] += v * v;
			t->asq[t->k + i] += v;
		}
	}
	t->acalls++;

	/*
	 * THE ONE MEASUREMENT THAT DECIDES WHETHER GPTQ IS WORTH DAYS.
	 *
	 * GPTQ's whole premise is that the activations are CORRELATED, so the
	 * error made rounding one weight can be pushed onto the others through
	 * the inverse Hessian. If the activations of this model are close to
	 * uncorrelated, H is nearly diagonal, there is nothing to push the
	 * error into, and GPTQ degenerates to round-to-nearest.
	 *
	 * A synthetic testbed cannot answer that, because iid Gaussian inputs
	 * have H = I by construction, which is exactly the case where the
	 * method cannot help. So accumulate the real thing for ONE tensor:
	 * CHARSIU_CALIB_H names it, and the covariance is dumped beside the
	 * means.
	 */
	/*
	 * VECTORS, NOT THE COVARIANCE. GPTQ needs H = X^T X, and at k = 8192
	 * that matrix is 512 MB per tensor in doubles, while the vectors it is
	 * built from are 8 MB. Keep the vectors, build H offline where numpy
	 * has BLAS: a Cholesky at k = 8192 is 5.5e11 flops and does not belong
	 * in a hand written loop.
	 */
	{
		const char *xd = getenv("CHARSIU_CALIB_X");
		unsigned cap = getenv("CHARSIU_CALIB_N")
			? (unsigned)atoi(getenv("CHARSIU_CALIB_N")) : 256;

		if (xd && t->nxcal < cap) {
			if (!t->xcal)
				t->xcal = malloc((size_t)cap * t->k
						 * sizeof(*t->xcal));
			if (t->xcal) {
				float *dst = t->xcal + (size_t)t->nxcal * t->k;

				for (uint64_t i = 0; i < t->k; i++)
					dst[i] = xf[i];
				t->nxcal++;
			}
		}
	}
	free(rx);
}

static int osplit_v = -1;

/*
 * CHARSIU_NPU_ASPLIT_STATS=1: what the split cost, printed at exit -- how
 * many activations took channels out (charsiu_act_split_stats), the float
 * half's calls and time, the columns copied out and the channels read in
 * place because a tensor's column cache was full.
 */
static unsigned long os_calls, os_rows, os_inplace, os_cols;
static double os_add_ms, os_prep_ms;

static double os_now_ms(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int os_stats(void);

static void os_print(void)
{
	unsigned long acts, asked, split, chans;

	charsiu_act_split_stats(&acts, &asked, &split, &chans);
	fprintf(stderr, "charsiu: int8 activation outlier split (T %.0f): %lu of %lu "
		"activations split (%lu past the quick test), %lu channels; float "
		"half %lu calls %lu rows %.1f ms, %lu columns copied in %.1f ms, "
		"%lu channel reads in place\n", charsiu_act_split_t(), split, acts,
		asked, chans, os_calls, os_rows, os_add_ms, os_cols, os_prep_ms,
		os_inplace);
}

static int os_stats(void)
{
	static int v = -1;

	if (v < 0) {
		v = charsiu_env_flag("CHARSIU_NPU_ASPLIT_STATS", 0);
		if (v)
			atexit(os_print);
	}
	return v;
}

int npu_osplit_on(void)
{
	int v = osplit_v;

	if (v < 0) {
		const char *e = getenv("CHARSIU_NPU_ASPLIT");

		if (e && *e)
			v = *e != '0';
		else
			v = 1;
		/* the output step's statistics would see the half-sum */
		if (npu_out8_mode() > 0)
			v = 0;
		osplit_v = v;
	}
	return v;
}

void npu_osplit_off(const char *why)
{
	if (npu_osplit_on())
		charsiu_details_say("charsiu: int8 activation outliers stay in the one "
			"scale (no float half): %s\n", why);
	osplit_v = 0;
}

/*
 * Whether a tensor's outlier codes can be had without t->q: plain int8 (one
 * rounding of the gguf's value by the stored scale, exactly what quant_rows
 * did), no k factor, no rotation, and the gguf tensor it was built from.
 */
int npu_outlier_recomputable(const struct npu_tensor *t)
{
	return t && t->src && !t->packed && !t->kscale && !t->rot;
}

/*
 * THE CODE AT (r, c), FROM t->q OR, ONCE THE MEMORY BUDGET HAS GIVEN t->q
 * BACK, FROM THE GGUF: the value gguf_row_f32 gives (its block alone,
 * through the same function, so the same bits), times quant_rows' id =
 * 1 / scale, rounded by lrintf (quant_rows' NEON form rounds to nearest
 * even as well) and clamped to +-127. tests/npu3588_host.c holds the two
 * equal on every code of a released tensor.
 */
static int ocode(const struct npu_tensor *t, uint64_t r, uint64_t c)
{
	const uint64_t grp = t->kgroup ? t->kgroup : t->k;
	const uint64_t ngrp = (t->k + grp - 1) / grp;
	float d, id, x;
	int v;

	if (t->q)
		return q_at(t->q + r * npu_q_stride_t(t), c, t->packed);
	if (!npu_outlier_recomputable(t)) {
		fprintf(stderr, "charsiu: %s: an outlier code was asked of a tensor "
			"whose codes were given back and cannot be recomputed\n",
			t->name);
		abort();
	}
	x = gguf_elem_f32(t->src, r, c);
	d = t->scale[r * ngrp + c / grp];
	id = d != 0.0f ? 1.0f / d : 0.0f;
	v = (int)lrintf(x * id);
	if (v > 127) v = 127;
	if (v < -127) v = -127;
	return v;
}

/* the new columns' rows r0 .. r0 + nr: each row of q read once for all */
struct ocopy_ctx {
	struct npu_tensor *t;
	unsigned first, nnew;
};

static void ocopy_items(void *v, uint64_t r0, uint64_t nr)
{
	const struct ocopy_ctx *c = v;
	struct npu_tensor *t = c->t;

	for (uint64_t r = r0; r < r0 + nr; r++)
		for (unsigned j = c->first; j < c->first + c->nnew; j++)
			t->ocol[(size_t)j * t->n + r] =
				(int8_t)ocode(t, r, (uint64_t)t->ochan[j]);
}

void npu_outlier_prepare(struct npu_tensor *t, unsigned no, const int *oi)
{
	const int st = no && os_stats();
	const double t0 = st ? os_now_ms() : 0.0;
	struct ocopy_ctx c = { t, t->nocol, 0 };

	for (unsigned j = 0; j < no; j++) {
		unsigned i;

		for (i = 0; i < t->nocol; i++)
			if (t->ochan[i] == oi[j])
				break;
		if (i < t->nocol || t->nocol == NPU_OCOLS)
			continue;
		if (t->nocol == t->ocap) {
			/* here, on the calling thread with no reader running */
			int8_t *g = realloc(t->ocol, (size_t)(t->ocap + 8) * t->n);

			if (!g)
				break;
			t->ocol = g;
			t->ocap += 8;
		}
		t->ochan[t->nocol++] = oi[j];
		c.nnew++;
	}
	/*
	 * A column is a strided walk, a cache miss a row; every new column of
	 * one call shares the walk. NOT over the pool: tried once on the
	 * simulator, the copies took 3634 ms against 268 ms serial (the RK3588
	 * backend's own work shares the pool; one run, not a priced arm), and
	 * a channel is copied once a tensor.
	 */
	if (c.nnew)
		ocopy_items(&c, 0, t->n);
	if (st) {
		__atomic_add_fetch(&os_cols, c.nnew, __ATOMIC_RELAXED);
		os_prep_ms += os_now_ms() - t0;
	}
}

void npu_outlier_add(const struct npu_tensor *t, unsigned no, const int *oi,
		     const float *ov, float *y, uint64_t row0, uint64_t nrows)
{
	const int pk = t->packed;
	const double mr = midrise_grid() ? 0.5 : 0.0;
	const size_t stride = npu_q_stride_t(t);
	const uint64_t grp = t->kgroup ? t->kgroup : t->k;
	const uint64_t ngrp = (t->k + grp - 1) / grp;
	const int8_t *col[CHARSIU_ACT_OMAX];

	int st;
	double t0 = 0.0;

	if (!no)
		return;
	st = os_stats();
	if (st)
		t0 = os_now_ms();
	if (no > CHARSIU_ACT_OMAX)
		no = CHARSIU_ACT_OMAX;
	for (unsigned j = 0; j < no; j++) {
		col[j] = NULL;
		for (unsigned i = 0; i < t->nocol; i++)
			if (t->ochan[i] == oi[j]) {
				col[j] = t->ocol + (size_t)i * t->n;
				break;
			}
		if (st && !col[j])
			__atomic_add_fetch(&os_inplace, 1, __ATOMIC_RELAXED);
	}
	/*
	 * ONE SUM FOR EVERY ROW, cached column or not, vector or not: the code
	 * is the same byte either way and the arithmetic is the same float
	 * operations in the same order (a multiply, then an add, never fused:
	 * the build is ISO C, which leaves contraction off), so the answer
	 * does not depend on which channels the cache kept or which loop ran.
	 * One scale a row (every int8 tensor):
	 *     acc = sum over j of (code_j + mr) * ov_j;  y += acc * scale[r]
	 * More than one (int4's K groups): each term carries its own scale.
	 */
	{
		const float mrf = (float)mr;
		unsigned cached = 1;
		uint64_t r = row0;

		for (unsigned j = 0; j < no; j++)
			cached &= col[j] != NULL;
#if defined(__ARM_NEON) && !defined(CHARSIU_NO_NEON)
		if (ngrp == 1 && cached) {
			const float32x4_t vmr = vdupq_n_f32(mrf);

			for (; r + 8 <= row0 + nrows; r += 8) {
				float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);

				for (unsigned j = 0; j < no; j++) {
					int16x8_t c = vmovl_s8(vld1_s8(col[j] + r));
					float32x4_t c0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(c)));
					float32x4_t c1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(c)));
					float32x4_t o = vdupq_n_f32(ov[j]);

					a0 = vaddq_f32(a0, vmulq_f32(vaddq_f32(c0, vmr), o));
					a1 = vaddq_f32(a1, vmulq_f32(vaddq_f32(c1, vmr), o));
				}
				vst1q_f32(y + r, vaddq_f32(vld1q_f32(y + r),
					  vmulq_f32(a0, vld1q_f32(t->scale + r))));
				vst1q_f32(y + r + 4, vaddq_f32(vld1q_f32(y + r + 4),
					  vmulq_f32(a1, vld1q_f32(t->scale + r + 4))));
			}
		}
#endif
		for (; r < row0 + nrows; r++) {
			float acc = 0.0f;

			for (unsigned j = 0; j < no; j++) {
				uint64_t c = (uint64_t)oi[j];
				int code = col[j] ? col[j][r]
					 : t->q ? q_at(t->q + r * stride, c, pk)
						: ocode(t, r, c);
				float term = ((float)code + mrf) * ov[j];

				if (ngrp > 1)
					term = term * t->scale[r * ngrp + c / grp];
				acc = acc + term;
			}
			y[r] = ngrp > 1 ? y[r] + acc : y[r] + acc * t->scale[r];
		}
	}
	if (st) {
		__atomic_add_fetch(&os_calls, 1, __ATOMIC_RELAXED);
		__atomic_add_fetch(&os_rows, nrows, __ATOMIC_RELAXED);
		os_add_ms += os_now_ms() - t0;     /* approximate across threads */
	}
}

void npu_matvec(const struct npu_tensor *t, const struct charsiu_act *a,
		float *y, uint64_t row0, uint64_t nrows)
{
	const int pk = t->packed;
	const size_t stride = npu_q_stride_t(t);

	/*
	 * The k factor rides on the ACTIVATION, so a tensor that has one needs
	 * its own quantisation of the same input vector. On the board this is
	 * one multiply a k before the pack; here it is done straight so the
	 * measurement is honest.
	 *
	 * PER CALL, NOT static. npu_matvec runs on the worker threads, and a
	 * static scratch buffer here was a race and a double free: three of
	 * the five exponents in the first sweep produced no output at all.
	 *
	 * AND IT WAS PER ROW, WHICH THE PARAGRAPH ABOVE ALREADY SAID IT
	 * SHOULD NOT BE. The scaled activation depends on `a` and on
	 * `t->kscale` and on nothing else -- `r` does not appear in it -- so
	 * every row of a tensor was mallocing k bytes, taking a maximum over
	 * k, quantising k values and freeing, to arrive at the same buffer the
	 * previous row had just built. On the output head that is 128256
	 * identical reconstructions of one vector, and it is why an AWQ arm of
	 * a ppl sweep runs several times longer than the arm with AWQ off.
	 *
	 * Hoisted, it is exactly the "per call" the note asked for. Same
	 * arithmetic in the same order, so the answer must not move by a
	 * digit -- which is the only test that can prove it.
	 */
	const int8_t *aq = a->q1;
	int8_t *free_after = NULL;
	float ad = a->d1;

	if (getenv("CHARSIU_CALIB") && row0 == 0)
		npu_calib_note((struct npu_tensor *)t, a);
	if (t->kscale || t->rot) {
		int8_t *tmp = malloc((size_t)t->k);
		float *xf = malloc((size_t)t->k * sizeof(float));
		float amax = 0.0f;

		if (!tmp || !xf) {
			free(tmp);
			free(xf);
			return;
		}
		for (uint64_t i = 0; i < t->k; i++)
			xf[i] = t->kscale ? a->f[i] * t->kscale[i] : a->f[i];
		if (t->rot)
			rot_apply(xf, t->k, t->rot);
		for (uint64_t i = 0; i < t->k; i++)
			if (fabsf(xf[i]) > amax) amax = fabsf(xf[i]);
		ad = amax / 127.0f;
		for (uint64_t i = 0; i < t->k; i++) {
			int v = (int)lrintf(xf[i] / (ad != 0.0f ? ad : 1.0f));

			if (v > 127) v = 127;
			if (v < -127) v = -127;
			tmp[i] = (int8_t)v;
		}
		free(xf);
		aq = tmp;
		free_after = tmp;
	}
	for (uint64_t r = 0; r < nrows; r++) {
		uint64_t n = row0 + r;
		const int8_t *qr = t->q + n * stride;

		uint64_t grp = t->kgroup ? t->kgroup : t->k;
		uint64_t ngrp = (t->k + grp - 1) / grp;
		double acc = 0.0;

		/*
		 * WHAT PRECISION IS THE ACTIVATION, REALLY.
		 *
		 * charsiu's int4 path already tells the hardware 16 bit
		 * activations: charsiu_effective_adtype returns FP16 and 0x100c
		 * carries bit 29. But the PACKING puts an int8 value in the high
		 * byte of that 16 bit slot, so the container is sixteen bits and
		 * the precision is eight. Every quality number measured so far
		 * used a->q1, which is that eight bit value, so the table is a
		 * measurement of w4a8.
		 *
		 * CHARSIU_NPU_A16 fills the slot instead: the activation stays
		 * at full precision and only the weights are four bits, which is
		 * what the vendor's W4A16 is and what makes a k factor possible
		 * at all, since spreading an eight bit activation's range is
		 * what destroyed it here.
		 */
		/*
		 * CHARSIU_NPU_A16_W4 (desk only) is A16 for the four bit
		 * tensors and the plain eight bit activation for the rest,
		 * which is what the board computes under INT8_LAYERS: its int4
		 * device reads a 16 bit activation and the second, eight bit
		 * device runs exact8 on charsiu_act_q1's codes.
		 */
		if (charsiu_env_flag("CHARSIU_NPU_A16", 0) ||
		    (pk && charsiu_env_flag("CHARSIU_NPU_A16_W4", 0))) {
			for (uint64_t g = 0; g < ngrp; g++) {
				uint64_t lo = g * grp;
				uint64_t len = lo + grp < t->k ? grp : t->k - lo;
				double part = 0.0;

				for (uint64_t i = lo; i < lo + len; i++) {
					double av = a->f[i];

					if (t->kscale)
						av *= t->kscale[i];
					part += (double)q_at(qr, i, pk) * av;
					if (midrise_grid())
						part += 0.5 * av;
				}
				acc += part * t->scale[n * ngrp + g];
			}
			y[n] = (float)acc;
			continue;
		}
		for (uint64_t g = 0; g < ngrp; g++) {
			uint64_t lo = g * grp;
			uint64_t len = lo + grp < t->k ? grp : t->k - lo;
			double part = pk
				? (double)qdot(qr, aq, lo, len)
				: (double)idot(qr + lo, aq + lo, len);

			/*
			 * THE MIDRISE HALF STEP BELONGS HERE TOO. This is the
			 * CPU reference for the same weights, and it computed
			 * sum(s * a) while scaling by a d that means
			 * w = (s + 0.5) * d. The first host test of the grid
			 * produced nothing but <|begin_of_text|> because of it,
			 * which is what a reference that disagrees with its own
			 * quantiser looks like.
			 */
			if (midrise_grid()) {
				double as = 0.0;

				for (uint64_t i = lo; i < lo + len; i++)
					as += (double)aq[i];
				part += 0.5 * as;
			}
			acc += part * t->scale[n * ngrp + g];
		}
		y[n] = (float)(acc * ad);
	}
	/* the split's float half, only where q1 itself was the operand */
	if (aq == a->q1)
		npu_outlier_add(t, (unsigned)a->no, a->oi, a->ov, y, row0, nrows);
	/* ONCE, AFTER THE LOOP. It used to be freed at the bottom of every
	 * iteration, which was consistent with allocating at the top of every
	 * iteration and is a double free the moment either one moves. */
	free(free_after);
}

static uint64_t npu_cal_calls(void)
{
	static long c = -1;

	if (c < 0) {
		const char *e = getenv("CHARSIU_NPU_CAL");

		c = e ? atol(e) : 32;
		if (c < 1)
			c = 1;
	}
	return (uint64_t)c;
}

int npu_out8_mode(void)
{
	static int m = -1;

	if (m < 0) {
		const char *e = getenv("CHARSIU_NPU_OUT8");

		m = e ? atoi(e) : 0;
	}
	return m;
}

void npu_quantise_output(struct npu_tensor *t, float *y, uint64_t n, int mode,
			 float a_scale)
{
	float amax = 0.0f, d, id;
	uint64_t clipped = 0;

	if (mode <= 0)
		return;

	for (uint64_t i = 0; i < n; i++) {
		float a = fabsf(y[i]);

		if (a > amax)
			amax = a;
	}

	if (t->amax_lo <= 0.0f || amax < t->amax_lo)
		t->amax_lo = amax;
	if (amax > t->amax_hi)
		t->amax_hi = amax;

	if (mode >= 2) {
		/*
		 * A coefficient buffer holds ONE set of numbers for the whole
		 * run, so the scale cannot look at the vector it is about to
		 * quantise.
		 *
		 * mode 2 freezes on the FIRST call, which is the worst possible
		 * calibration and not a fair test of the idea. mode 3 tracks the
		 * running maximum over the first CHARSIU_NPU_CAL calls (32 by
		 * default, so several tokens) and freezes after that, which is
		 * what a calibration pass would actually produce.
		 */
		uint64_t cal = mode >= 3 ? npu_cal_calls() : 1;

		if (t->out_calls < cal && a_scale > 0.0f)
			t->out_ascale = a_scale;
		if (t->out_calls < cal) {
			float want = amax / 127.0f;

			if (want > t->out_scale)
				t->out_scale = want;
		}
		d = t->out_scale;
		/*
		 * MODE 4: THE FROZEN PART IS PER CHANNEL, THE MOVING PART
		 * IS THE ACTIVATION'S OWN SCALE.
		 *
		 * The note above says a coefficient buffer cannot look at the
		 * vector it is about to quantise, and that is true. It does not
		 * need to. The output of a projection is
		 *
		 *     sum(w_q * a_q) * w_scale * a_scale
		 *
		 * so its magnitude is PROPORTIONAL to a_scale, which is the
		 * activation's own absmax over 127 and is computed at pack
		 * time, before the dispatch. Freeze the rest and let a_scale
		 * carry the per-token movement -- which is exactly the 2971x
		 * that job.c refused a byte for.
		 *
		 * The calibration therefore records amax / a_scale rather than
		 * amax, and this multiplies it back.
		 */
		if (mode >= 4 && t->out_ascale > 0.0f && a_scale > 0.0f)
			d = t->out_scale * (a_scale / t->out_ascale);
	} else {
		d = amax / 127.0f;
	}

	id = d != 0.0f ? 1.0f / d : 0.0f;
	for (uint64_t i = 0; i < n; i++) {
		int v = (int)lrintf(y[i] * id);

		if (v > 127) { v = 127; clipped++; }
		if (v < -127) { v = -127; clipped++; }
		y[i] = (float)v * d;
	}
	t->out_clip += (double)clipped / (double)n;
	t->out_calls++;
}

/*
 * What a FIXED output scale is up against.
 *
 * The scale a coefficient buffer holds has to cover the largest vector the
 * model will ever produce, and every other vector then uses 127 divided by how
 * much larger that one was. This prints that ratio.
 */
void npu_report(const struct npu_tensor *t, unsigned count)
{
	fprintf(stderr, "\n%-28s  %10s %10s %8s  %8s\n",
		"tensor", "min |y|", "max |y|", "ratio", "clip%");
	for (unsigned i = 0; i < count; i++) {
		const struct npu_tensor *x = &t[i];

		if (!x->out_calls)
			continue;
		fprintf(stderr, "%-28s  %10.3f %10.3f %8.1f  %8.3f\n",
			x->name, (double)x->amax_lo, (double)x->amax_hi,
			x->amax_lo > 0.0f ? (double)(x->amax_hi / x->amax_lo) : 0.0,
			x->out_clip / (double)x->out_calls * 100.0);
	}
}

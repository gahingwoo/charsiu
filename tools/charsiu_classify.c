// SPDX-License-Identifier: GPL-2.0
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */
/*
 * What is in a picture, from an image classifier (MobileNet and its kind).
 *
 *   charsiu_classify MODEL.tflite IMAGE [--labels FILE] [--top N] [--cpu]
 *                    [--runs N] [--threads N] [--runtime DIR] [--details]
 *
 * THE NPU HALF IS MESA'S, NOT OURS. A classifier is a graph of convolutions,
 * and charsiu's own encoder speaks matmuls. Mesa's Teflon delegate already
 * compiles conv/depthwise/add/fully-connected int8 graphs for the rocket
 * driver, so this program is the small piece around it: TensorFlow Lite's C
 * API runs the graph, Teflon takes the operations the NPU can do, and the CPU
 * (XNNPACK) does the rest -- or all of it, when there is no NPU to be had.
 *
 * NOTHING IS LINKED, EVERYTHING IS OPENED. libtensorflowlite_c.so and the
 * per-SoC libteflon.so are not part of charsiu's build; `charsiu pull
 * mobilenet-v1` fetches them. So they are dlopen()ed by path, the dozen C API
 * functions are resolved by name, and a board without them gets a sentence
 * saying so instead of a loader error. The C API's types used here are only
 * pointers and three enum values, which have not moved since TensorFlow 2.3.
 *
 * WHICH Teflon: Mesa's rocket driver for the RK3588 is upstream; the RK3576
 * and the RK3566/RK3568 need branches of their own. Each is built into
 * libteflon-<soc>.so and the one for this SoC is loaded (see socname()).
 *
 * THE ONE LINE AND THE DETAILS. By default this prints the top labels and one
 * plain sentence: where it ran, how long a picture took, and, when it was the
 * CPU, why. --details (or CHARSIU_DETAILS=1) adds the technical lines: the
 * libraries, the SoC reading, how many operations went to the NPU, the first
 * run's time and what the libraries themselves printed.
 *
 * Exit status: 0 classified; 1 failed; 2 usage; 3 the runtime is not here.
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "charsiu.h"
#include "charsiu_vision.h"   /* charsiu_image_load (src/image.c) */

/* ---- the TensorFlow Lite C API, as much of it as this uses ------------- */

enum { TFL_OK = 0 };
enum { TFL_FLOAT32 = 1, TFL_UINT8 = 3, TFL_INT8 = 9 };

struct tfl_qparams { float scale; int32_t zero_point; };
struct tfl_intarray { int size; int data[]; };

/*
 * TfLiteDelegate's first two members. The C API has kept this layout since
 * delegates existed (data_, then Prepare); Prepare is wrapped below to count
 * what the delegate took, and nothing else of the struct is touched.
 */
struct tfl_delegate_head {
	void *data_;
	int (*Prepare)(void *context, void *delegate);
};

/*
 * And TfLiteContext's first two: the delegate ABI itself. Every delegate,
 * Teflon included, reads the execution plan through this pointer in its
 * Prepare, so it cannot move without breaking all of them.
 */
struct tfl_context_head {
	size_t tensors_size;
	int (*GetExecutionPlan)(void *context, struct tfl_intarray **plan);
};

static struct tfl {
	void *h;
	const char *(*Version)(void);
	void *(*ModelCreateFromFile)(const char *);
	void (*ModelDelete)(void *);
	void *(*OptionsCreate)(void);
	void (*OptionsDelete)(void *);
	void (*OptionsSetNumThreads)(void *, int);
	void (*OptionsAddDelegate)(void *, void *);
	void (*OptionsSetErrorReporter)(void *,
		void (*)(void *, const char *, va_list), void *);
	void *(*InterpreterCreate)(const void *, const void *);
	void (*InterpreterDelete)(void *);
	int (*AllocateTensors)(void *);
	int (*Invoke)(void *);
	void *(*GetInputTensor)(const void *, int32_t);
	const void *(*GetOutputTensor)(const void *, int32_t);
	int (*TensorType)(const void *);
	int32_t (*TensorNumDims)(const void *);
	int32_t (*TensorDim)(const void *, int32_t);
	size_t (*TensorByteSize)(const void *);
	void *(*TensorData)(const void *);
	struct tfl_qparams (*TensorQuant)(const void *);
} T;

static int tfl_open(const char *path, char *why, size_t n)
{
	T.h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
	if (!T.h) {
		snprintf(why, n, "%s", dlerror());
		return -1;
	}
#define SYM(f, name) do { \
		*(void **)&T.f = dlsym(T.h, name); \
		if (!T.f) { snprintf(why, n, "%.300s has no %s", path, name); return -1; } \
	} while (0)
	SYM(Version, "TfLiteVersion");
	SYM(ModelCreateFromFile, "TfLiteModelCreateFromFile");
	SYM(ModelDelete, "TfLiteModelDelete");
	SYM(OptionsCreate, "TfLiteInterpreterOptionsCreate");
	SYM(OptionsDelete, "TfLiteInterpreterOptionsDelete");
	SYM(OptionsSetNumThreads, "TfLiteInterpreterOptionsSetNumThreads");
	SYM(OptionsAddDelegate, "TfLiteInterpreterOptionsAddDelegate");
	SYM(OptionsSetErrorReporter, "TfLiteInterpreterOptionsSetErrorReporter");
	SYM(InterpreterCreate, "TfLiteInterpreterCreate");
	SYM(InterpreterDelete, "TfLiteInterpreterDelete");
	SYM(AllocateTensors, "TfLiteInterpreterAllocateTensors");
	SYM(Invoke, "TfLiteInterpreterInvoke");
	SYM(GetInputTensor, "TfLiteInterpreterGetInputTensor");
	SYM(GetOutputTensor, "TfLiteInterpreterGetOutputTensor");
	SYM(TensorType, "TfLiteTensorType");
	SYM(TensorNumDims, "TfLiteTensorNumDims");
	SYM(TensorDim, "TfLiteTensorDim");
	SYM(TensorByteSize, "TfLiteTensorByteSize");
	SYM(TensorData, "TfLiteTensorData");
	SYM(TensorQuant, "TfLiteTensorQuantizationParams");
#undef SYM
	return 0;
}

/* ---- what the libraries say, kept for --details ------------------------ */

static char tfl_err[1024];

static void reporter(void *u, const char *fmt, va_list ap)
{
	size_t l = strlen(tfl_err);

	(void)u;
	if (l + 2 >= sizeof(tfl_err))
		return;
	vsnprintf(tfl_err + l, sizeof(tfl_err) - l - 1, fmt, ap);
	l = strlen(tfl_err);
	if (l && tfl_err[l - 1] != '\n' && l + 1 < sizeof(tfl_err)) {
		tfl_err[l] = '\n';
		tfl_err[l + 1] = 0;
	}
}

/*
 * TensorFlow Lite's INFO lines and Mesa's own fprintf go to fd 2, and none of
 * it is for the person who asked what is in a photo. So fd 2 points at a
 * temporary file while the libraries are loaded and run, and what landed
 * there is printed under --details.
 */
static int saved_fd2 = -1;
static FILE *quiet_log;

static void quiet_begin(void)
{
	fflush(stderr);
	if (!quiet_log)
		quiet_log = tmpfile();
	if (!quiet_log)
		return;
	saved_fd2 = dup(2);
	if (saved_fd2 >= 0)
		dup2(fileno(quiet_log), 2);
}

static void quiet_end(void)
{
	fflush(stderr);
	if (saved_fd2 >= 0) {
		dup2(saved_fd2, 2);
		close(saved_fd2);
		saved_fd2 = -1;
	}
}

static void quiet_dump(void)
{
	char line[512];

	if (!quiet_log)
		return;
	rewind(quiet_log);
	while (fgets(line, sizeof(line), quiet_log))
		fprintf(stderr, "  | %s", line);
}

/* ---- which SoC, and is its NPU there ----------------------------------- */

static int dt_has(const char *buf, size_t len, const char *want)
{
	size_t i = 0;

	while (i < len) {
		if (!strcmp(buf + i, want))
			return 1;
		i += strlen(buf + i) + 1;
	}
	return 0;
}

static size_t dt_read(const char *path, char *buf, size_t n)
{
	FILE *f = fopen(path, "rb");
	size_t len;

	if (!f)
		return 0;
	len = fread(buf, 1, n - 1, f);
	fclose(f);
	buf[len] = 0;
	return len;
}

/*
 * rk3588, rk3576 or rk356x (the RK3566 and RK3568 share one NPU and one
 * Teflon), "other" or "unknown". The rocket core's compatible first, as
 * src/device.c reads it, then the machine's; CHARSIU_SOC overrides and
 * CHARSIU_SOC_ROOT is the test hook.
 */
static const char *socname(char *what, size_t n)
{
	static const struct { const char *dt, *soc; } map[] = {
		{ "rockchip,rk3588-rknn-core", "rk3588" },
		{ "rockchip,rk3576-rknn-core", "rk3576" },
		{ "rockchip,rk3568-rknn-core", "rk356x" },
		{ "rockchip,rk3566-rknn-core", "rk356x" },
		{ "rockchip,rk3588", "rk3588" },
		{ "rockchip,rk3588s", "rk3588" },
		{ "rockchip,rk3576", "rk3576" },
		{ "rockchip,rk3568", "rk356x" },
		{ "rockchip,rk3566", "rk356x" },
	};
	const char *root = getenv("CHARSIU_SOC_ROOT"), *env = getenv("CHARSIU_SOC");
	char dir[400], path[512], buf[512];
	struct dirent *d;
	size_t len, i;
	DIR *dp;

	if (env && *env) {
		snprintf(what, n, "CHARSIU_SOC=%s", env);
		if (!strcmp(env, "rk3566") || !strcmp(env, "rk3568"))
			return "rk356x";
		return env;
	}
	if (!root)
		root = "";
	snprintf(dir, sizeof(dir), "%s/sys/bus/platform/drivers/rocket", root);
	dp = opendir(dir);
	while (dp && (d = readdir(dp))) {
		if (d->d_name[0] == '.')
			continue;
		snprintf(path, sizeof(path), "%s/%.64s/of_node/compatible", dir,
			 d->d_name);
		len = dt_read(path, buf, sizeof(buf));
		if (!len)
			continue;
		closedir(dp);
		snprintf(what, n, "%.200s, from %.300s", buf, path);
		for (i = 0; i < 4; i++)
			if (dt_has(buf, len, map[i].dt))
				return map[i].soc;
		return "other";
	}
	if (dp)
		closedir(dp);
	snprintf(path, sizeof(path), "%s/proc/device-tree/compatible", root);
	len = dt_read(path, buf, sizeof(buf));
	if (!len) {
		snprintf(what, n, "no rocket core and no %s", path);
		return "unknown";
	}
	snprintf(what, n, "%.200s, from %.300s", buf, path);
	for (i = 4; i < sizeof(map) / sizeof(map[0]); i++)
		if (dt_has(buf, len, map[i].dt))
			return map[i].soc;
	return "other";
}

static const char *soc_label(const char *soc)
{
	if (!strcmp(soc, "rk3588")) return "RK3588";
	if (!strcmp(soc, "rk3576")) return "RK3576";
	if (!strcmp(soc, "rk356x")) return "RK3566/RK3568";
	return soc;
}

/*
 * The accel node Teflon will open: the first /dev/accel/accel*. Returns 0
 * when one is there and this user may open it, else a reason in `why`.
 */
static int npu_node(char *why, size_t n, char *node, size_t nn)
{
	const char *root = getenv("CHARSIU_SOC_ROOT");
	char dir[400];
	struct dirent *d;
	DIR *dp;

	snprintf(dir, sizeof(dir), "%s/dev/accel", root ? root : "");
	dp = opendir(dir);
	node[0] = 0;
	while (dp && (d = readdir(dp))) {
		if (strncmp(d->d_name, "accel", 5))
			continue;
		snprintf(node, nn, "%s/%.64s", dir, d->d_name);
		break;
	}
	if (dp)
		closedir(dp);
	if (!node[0]) {
		snprintf(why, n, "there is no NPU device (nothing in %s: the rocket "
			 "driver is not loaded)", dir);
		return -1;
	}
	if (access(node, R_OK | W_OK)) {
		snprintf(why, n, "you may not open the NPU (%s); "
			 "sudo usermod -aG render $USER, then log in again", node);
		return -1;
	}
	return 0;
}

/* ---- the runtime directory --------------------------------------------- */

static int is_file(const char *p)
{
	return access(p, R_OK) == 0;
}

/*
 * The first of --runtime, $CHARSIU_VISION_RUNTIME, the directory this binary
 * is in, $CHARSIU_HOME/vision ($HOME/.charsiu/vision) and /opt/charsiu/vision
 * that holds libtensorflowlite_c.so.
 */
static int find_runtime(const char *opt, const char *argv0, char *out, size_t n)
{
	const char *home = getenv("HOME"), *ch = getenv("CHARSIU_HOME");
	const char *rt = getenv("CHARSIU_VISION_RUNTIME");
	char cand[6][512], test[600], self[512];
	ssize_t sl;
	int i, k = 0;

	if (opt) {
		snprintf(out, n, "%s", opt);
		snprintf(test, sizeof(test), "%s/libtensorflowlite_c.so", out);
		return is_file(test) ? 0 : -1;
	}
	if (rt && *rt)
		snprintf(cand[k++], sizeof(cand[0]), "%s", rt);
	sl = readlink("/proc/self/exe", self, sizeof(self) - 1);
	if (sl > 0) {
		char *s;

		self[sl] = 0;
		s = strrchr(self, '/');
		if (s) {
			*s = 0;
			snprintf(cand[k++], sizeof(cand[0]), "%s", self);
		}
	}
	(void)argv0;
	if (ch && *ch)
		snprintf(cand[k++], sizeof(cand[0]), "%s/vision", ch);
	else if (home && *home)
		snprintf(cand[k++], sizeof(cand[0]), "%s/.charsiu/vision", home);
	snprintf(cand[k++], sizeof(cand[0]), "/opt/charsiu/vision");
	for (i = 0; i < k; i++) {
		snprintf(test, sizeof(test), "%.500s/libtensorflowlite_c.so", cand[i]);
		if (is_file(test)) {
			snprintf(out, n, "%.500s", cand[i]);
			return 0;
		}
	}
	return -1;
}

/* ---- the NPU delegate -------------------------------------------------- */

static struct {
	void *h;
	void *(*create)(char **, char **, size_t, void (*)(const char *));
	void (*destroy)(void *);
	int (*prepare)(void *, void *);
	int before, after, parts, counted;
} TF;

static char teflon_err[512];

static void teflon_report(const char *msg)
{
	snprintf(teflon_err, sizeof(teflon_err), "%s", msg);
}

/*
 * Teflon's Prepare, with the execution plan read before and after it. The
 * delegate's kernels are appended after the model's own nodes, so after the
 * replacement every plan entry with an index past the old last node is one
 * delegated partition, and the rest are operations left on the CPU.
 */
static int prepare_counted(void *context, void *delegate)
{
	int (*get_plan)(void *, struct tfl_intarray **) =
		((struct tfl_context_head *)context)->GetExecutionPlan;
	struct tfl_intarray *plan = NULL;
	int rc, i, maxn = -1;

	if (get_plan && get_plan(context, &plan) == TFL_OK && plan) {
		TF.before = plan->size;
		for (i = 0; i < plan->size; i++)
			if (plan->data[i] > maxn)
				maxn = plan->data[i];
	}
	rc = TF.prepare(context, delegate);
	plan = NULL;
	if (rc == TFL_OK && maxn >= 0 &&
	    get_plan(context, &plan) == TFL_OK && plan) {
		TF.after = plan->size;
		TF.parts = 0;
		for (i = 0; i < plan->size; i++)
			if (plan->data[i] > maxn)
				TF.parts++;
		TF.counted = 1;
	}
	return rc;
}

/*
 * Load libdrm (ours, by path, so an older system copy cannot stand in for
 * it: libteflon's NEEDED entry is then satisfied by the one already loaded)
 * and this SoC's libteflon, and ask it for a delegate. NULL with a reason.
 */
static void *teflon_open(const char *rtdir, const char *soc, char *why,
			 size_t n, char *libpath, size_t ln)
{
	char drm[600];
	void *d;

	snprintf(libpath, ln, "%.300s/libteflon-%.16s.so", rtdir, soc);
	if (!is_file(libpath)) {
		snprintf(why, n, "the NPU delegate for the %s is not installed "
			 "(%.300s); charsiu pull mobilenet-v1 fetches it",
			 soc_label(soc), libpath);
		return NULL;
	}
	snprintf(drm, sizeof(drm), "%s/libdrm.so.2", rtdir);
	if (is_file(drm))
		dlopen(drm, RTLD_NOW | RTLD_GLOBAL);
	TF.h = dlopen(libpath, RTLD_NOW | RTLD_LOCAL);
	if (!TF.h) {
		snprintf(why, n, "the NPU delegate would not load (%s)", dlerror());
		return NULL;
	}
	*(void **)&TF.create = dlsym(TF.h, "tflite_plugin_create_delegate");
	*(void **)&TF.destroy = dlsym(TF.h, "tflite_plugin_destroy_delegate");
	if (!TF.create || !TF.destroy) {
		snprintf(why, n, "%.300s is not a TensorFlow Lite delegate", libpath);
		return NULL;
	}
	teflon_err[0] = 0;
	d = TF.create(NULL, NULL, 0, teflon_report);
	if (!d) {
		snprintf(why, n, "Mesa's NPU delegate could not open the NPU%s%s",
			 teflon_err[0] ? ": " : "", teflon_err);
		return NULL;
	}
	TF.prepare = ((struct tfl_delegate_head *)d)->Prepare;
	if (TF.prepare)
		((struct tfl_delegate_head *)d)->Prepare = prepare_counted;
	return d;
}

/* ---- the picture ------------------------------------------------------- */

/*
 * charsiu_image_load gives [3][side][side] in 0..1 from the same half-pixel
 * bilinear the vision towers use; a classifier wants [side][side][3] in its
 * own input type. uint8: the pixel. int8: the pixel - 128. float: -1..1,
 * which is what the float MobileNets were trained on.
 */
static int fill_input(void *in, int type, const float *chw, int side)
{
	size_t px = (size_t)side * side, i;
	int c;

	for (i = 0; i < px; i++)
		for (c = 0; c < 3; c++) {
			float v = chw[c * px + i] * 255.0f;
			long q = lrintf(v);

			if (q < 0) q = 0;
			if (q > 255) q = 255;
			switch (type) {
			case TFL_UINT8: ((uint8_t *)in)[i * 3 + c] = (uint8_t)q; break;
			case TFL_INT8:  ((int8_t *)in)[i * 3 + c] = (int8_t)(q - 128); break;
			case TFL_FLOAT32:
				((float *)in)[i * 3 + c] = v / 127.5f - 1.0f; break;
			default: return -1;
			}
		}
	return 0;
}

static double now_ms(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int cmp_d(const void *a, const void *b)
{
	double x = *(const double *)a, y = *(const double *)b;

	return x < y ? -1 : x > y;
}

/* ---- labels ------------------------------------------------------------ */

static char **labels_read(const char *path, int *count)
{
	char line[512], **v = NULL;
	FILE *f = fopen(path, "r");
	int n = 0, cap = 0;

	*count = 0;
	if (!f)
		return NULL;
	while (fgets(line, sizeof(line), f)) {
		line[strcspn(line, "\r\n")] = 0;
		if (n == cap) {
			char **nv;

			cap = cap ? cap * 2 : 1024;
			nv = realloc(v, (size_t)cap * sizeof(*v));
			if (!nv)
				break;
			v = nv;
		}
		v[n++] = strdup(line);
	}
	fclose(f);
	*count = n;
	return v;
}

/* ---- one interpreter, with or without the delegate --------------------- */

struct run {
	void *model, *opts, *it;
	int out_n, out_type;
	struct tfl_qparams oq;
	double first_ms, ms;
};

static void run_free(struct run *r)
{
	if (r->it) T.InterpreterDelete(r->it);
	if (r->opts) T.OptionsDelete(r->opts);
	r->it = r->opts = NULL;
}

/*
 * Build, fill, run `runs` times after one warm-up, and leave the output in
 * the interpreter. 0, or -1 with a reason.
 */
static int run_once(struct run *r, void *model, void *delegate, int threads,
		    const float *chw, int runs, const char *dump, char *why,
		    size_t n)
{
	void *in;
	const void *out;
	double *t;
	int i, side, type;

	memset(r, 0, sizeof(*r));
	r->model = model;
	r->opts = T.OptionsCreate();
	T.OptionsSetNumThreads(r->opts, threads);
	T.OptionsSetErrorReporter(r->opts, reporter, NULL);
	if (delegate)
		T.OptionsAddDelegate(r->opts, delegate);
	r->it = T.InterpreterCreate(model, r->opts);
	if (!r->it) {
		snprintf(why, n, "the interpreter could not be built%s",
			 delegate ? " with the NPU delegate" : "");
		return -1;
	}
	if (T.AllocateTensors(r->it) != TFL_OK) {
		snprintf(why, n, "its tensors could not be allocated");
		return -1;
	}
	in = T.GetInputTensor(r->it, 0);
	type = T.TensorType(in);
	if (T.TensorNumDims(in) != 4 || T.TensorDim(in, 3) != 3 ||
	    T.TensorDim(in, 1) != T.TensorDim(in, 2)) {
		snprintf(why, n, "this model does not take one square RGB picture");
		return -1;
	}
	side = T.TensorDim(in, 1);
	if (fill_input(T.TensorData(in), type, chw, side)) {
		snprintf(why, n, "this model's input type (%d) is not uint8, int8 "
			 "or float32", type);
		return -1;
	}
	if (dump) {
		FILE *f = fopen(dump, "wb");

		if (f) {
			fwrite(T.TensorData(in), 1, T.TensorByteSize(in), f);
			fclose(f);
		}
	}
	t = calloc((size_t)runs, sizeof(*t));
	if (!t) {
		snprintf(why, n, "out of memory");
		return -1;
	}
	r->first_ms = now_ms();
	if (T.Invoke(r->it) != TFL_OK) {
		free(t);
		snprintf(why, n, "the run failed");
		return -1;
	}
	r->first_ms = now_ms() - r->first_ms;
	for (i = 0; i < runs; i++) {
		double a = now_ms();

		if (T.Invoke(r->it) != TFL_OK) {
			free(t);
			snprintf(why, n, "run %d failed", i + 2);
			return -1;
		}
		t[i] = now_ms() - a;
	}
	qsort(t, (size_t)runs, sizeof(*t), cmp_d);
	r->ms = runs ? t[runs / 2] : r->first_ms;
	free(t);
	out = T.GetOutputTensor(r->it, 0);
	r->out_type = T.TensorType(out);
	r->out_n = (int)T.TensorByteSize(out) /
		   (r->out_type == TFL_FLOAT32 ? 4 : 1);
	r->oq = T.TensorQuant(out);
	if (r->out_type != TFL_UINT8 && r->out_type != TFL_INT8 &&
	    r->out_type != TFL_FLOAT32) {
		snprintf(why, n, "this model's output type (%d) is not one this "
			 "reads", r->out_type);
		return -1;
	}
	return 0;
}

static float score_at(const struct run *r, const void *data, int i)
{
	float s = r->oq.scale > 0 ? r->oq.scale : 1.0f;

	switch (r->out_type) {
	case TFL_UINT8: return s * ((int)((const uint8_t *)data)[i] - r->oq.zero_point);
	case TFL_INT8:  return s * ((int)((const int8_t *)data)[i] - r->oq.zero_point);
	default:        return ((const float *)data)[i];
	}
}

static void usage(FILE *f)
{
	fprintf(f,
"usage: charsiu_classify MODEL.tflite IMAGE [options]\n"
"  --labels FILE   one label per line (index 0 = output 0)\n"
"  --top N         how many answers (default 5)\n"
"  --cpu           run on the CPU even when the NPU is there\n"
"  --runs N        timed runs after the first (default 3); the median is shown\n"
"  --threads N     CPU threads (default: the CPU count, at most 4)\n"
"  --runtime DIR   where libtensorflowlite_c.so and libteflon-<soc>.so are\n"
"  --details       the technical lines too (also CHARSIU_DETAILS=1)\n"
"  --raw           print every output as 'index value' (the quantized\n"
"                  integer for an int8/uint8 model), for comparisons\n"
"  --dump-input F  write the input tensor's bytes to F\n");
}

int main(int argc, char **argv)
{
	const char *model_path = NULL, *image = NULL, *labels_path = NULL;
	const char *rt_opt = NULL, *dump = NULL, *soc, *env;
	char rtdir[512], lib[600] = "", tflib[600], why[512], node[512] = "", what[600] = "";
	char npu_why[640] = "";
	int top = 5, runs = 3, threads = 0, cpu_only = 0, details = 0, raw = 0;
	int i, nlab = 0, on_npu = 0, tried_npu = 0, side, rc = 1;
	char **labels = NULL;
	void *model = NULL, *delegate = NULL;
	struct run r;
	float *chw = NULL;
	long ncpu;

	if (argc > 1 && !strcmp(argv[1], "--version")) {
		printf("%s\n", CHARSIU_BUILD);
		return 0;
	}
	for (i = 1; i < argc; i++) {
		const char *a = argv[i];

		if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
			usage(stdout);
			return 0;
		} else if (!strcmp(a, "--cpu")) {
			cpu_only = 1;
		} else if (!strcmp(a, "--details")) {
			details = 1;
		} else if (!strcmp(a, "--raw")) {
			raw = 1;
		} else if (i + 1 < argc && !strcmp(a, "--labels")) {
			labels_path = argv[++i];
		} else if (i + 1 < argc && !strcmp(a, "--top")) {
			top = atoi(argv[++i]);
		} else if (i + 1 < argc && !strcmp(a, "--runs")) {
			runs = atoi(argv[++i]);
		} else if (i + 1 < argc && !strcmp(a, "--threads")) {
			threads = atoi(argv[++i]);
		} else if (i + 1 < argc && !strcmp(a, "--runtime")) {
			rt_opt = argv[++i];
		} else if (i + 1 < argc && !strcmp(a, "--dump-input")) {
			dump = argv[++i];
		} else if (a[0] == '-' && a[1]) {
			fprintf(stderr, "charsiu_classify: unknown option %s\n", a);
			usage(stderr);
			return 2;
		} else if (!model_path) {
			model_path = a;
		} else if (!image) {
			image = a;
		} else {
			usage(stderr);
			return 2;
		}
	}
	if (!model_path || !image || top < 1 || runs < 0) {
		usage(stderr);
		return 2;
	}
	env = getenv("CHARSIU_DETAILS");
	if (env && *env && strcmp(env, "0"))
		details = 1;
	ncpu = sysconf(_SC_NPROCESSORS_ONLN);
	if (threads <= 0)
		threads = ncpu > 4 ? 4 : (ncpu > 0 ? (int)ncpu : 1);

	if (find_runtime(rt_opt, argv[0], rtdir, sizeof(rtdir))) {
		fprintf(stderr, "charsiu: the vision runtime is not installed "
			"(TensorFlow Lite and the NPU delegate); "
			"charsiu pull mobilenet-v1 fetches it.\n");
		if (details)
			fprintf(stderr, "  looked for libtensorflowlite_c.so in "
				"%s, $CHARSIU_VISION_RUNTIME, beside this program, "
				"$CHARSIU_HOME/vision (~/.charsiu/vision) and "
				"/opt/charsiu/vision\n", rt_opt ? rt_opt : "(no --runtime)");
		return 3;
	}
	snprintf(tflib, sizeof(tflib), "%s/libtensorflowlite_c.so", rtdir);
	if (tfl_open(tflib, why, sizeof(why))) {
		fprintf(stderr, "charsiu: TensorFlow Lite would not load: %s\n", why);
		return 3;
	}

	chw = NULL;
	quiet_begin();
	model = T.ModelCreateFromFile(model_path);
	quiet_end();
	if (!model) {
		fprintf(stderr, "charsiu: %s is not a model TensorFlow Lite can read\n",
			model_path);
		if (details)
			quiet_dump();
		return 1;
	}

	/* the input side, from a CPU interpreter that is thrown away */
	{
		void *o = T.OptionsCreate(), *it;
		void *in;

		quiet_begin();
		it = T.InterpreterCreate(model, o);
		quiet_end();
		if (!it) {
			fprintf(stderr, "charsiu: %s would not build an interpreter\n",
				model_path);
			T.OptionsDelete(o);
			goto out;
		}
		in = T.GetInputTensor(it, 0);
		side = T.TensorNumDims(in) == 4 ? T.TensorDim(in, 1) : 0;
		T.InterpreterDelete(it);
		T.OptionsDelete(o);
		if (side < 1 || side > 4096) {
			fprintf(stderr, "charsiu: %s does not take a picture\n",
				model_path);
			goto out;
		}
	}
	{
		char err[512];

		chw = charsiu_image_load(image, (unsigned)side, err, sizeof(err));
		if (!chw) {
			fprintf(stderr, "charsiu: cannot read the picture: %s\n", err);
			goto out;
		}
	}

	/* the NPU, if there is one and it was not declined */
	soc = socname(what, sizeof(what));
	if (cpu_only) {
		snprintf(npu_why, sizeof(npu_why), "you asked for the CPU (--cpu)");
	} else if (strcmp(soc, "rk3588") && strcmp(soc, "rk3576") &&
		   strcmp(soc, "rk356x")) {
		snprintf(npu_why, sizeof(npu_why), "this board has no NPU that "
			 "charsiu's vision path knows (RK3588, RK3576, RK3566/RK3568)");
	} else if (npu_node(why, sizeof(why), node, sizeof(node))) {
		snprintf(npu_why, sizeof(npu_why), "%s", why);
	} else {
		tried_npu = 1;
		quiet_begin();
		delegate = teflon_open(rtdir, soc, why, sizeof(why), lib, sizeof(lib));
		quiet_end();
		if (!delegate)
			snprintf(npu_why, sizeof(npu_why), "%s", why);
	}

	if (delegate) {
		tfl_err[0] = 0;
		quiet_begin();
		rc = run_once(&r, model, delegate, threads, chw, runs, dump, why,
			      sizeof(why));
		quiet_end();
		if (rc == 0 && TF.counted && TF.parts == 0) {
			snprintf(npu_why, sizeof(npu_why), "the NPU delegate took no "
				 "operation of this model");
			on_npu = 0;
		} else if (rc == 0) {
			on_npu = 1;
		} else {
			snprintf(npu_why, sizeof(npu_why), "the NPU run failed (%s%s%.*s)",
				 why, tfl_err[0] ? ": " : "",
				 (int)strcspn(tfl_err, "\n"), tfl_err);
		}
		if (!on_npu)
			run_free(&r);
	}
	if (!on_npu) {
		tfl_err[0] = 0;
		quiet_begin();
		rc = run_once(&r, model, NULL, threads, chw, runs, dump, why,
			      sizeof(why));
		quiet_end();
		if (rc) {
			fprintf(stderr, "charsiu: %s: %s%s%s\n", model_path, why,
				tfl_err[0] ? ": " : "", tfl_err);
			if (details)
				quiet_dump();
			goto out;
		}
	}

	{
		const void *data = T.TensorData(T.GetOutputTensor(r.it, 0));
		int *idx, k, j, off = 0;

		if (labels_path) {
			labels = labels_read(labels_path, &nlab);
			if (!labels)
				fprintf(stderr, "charsiu: cannot read %s; printing "
					"class numbers\n", labels_path);
		}
		/*
		 * A list without the "background" row the 1001-way models have
		 * is one short; any other count is a list for another model, and
		 * naming classes from it would be confidently wrong.
		 */
		if (labels && nlab == r.out_n - 1) {
			off = 1;
		} else if (labels && nlab != r.out_n) {
			fprintf(stderr, "charsiu: %s has %d labels and this model %d "
				"classes; printing class numbers\n", labels_path,
				nlab, r.out_n);
			for (j = 0; j < nlab; j++)
				free(labels[j]);
			free(labels);
			labels = NULL;
			nlab = 0;
		}
		if (raw) {
			for (j = 0; j < r.out_n; j++)
				if (r.out_type == TFL_UINT8)
					printf("%d %d\n", j, ((const uint8_t *)data)[j]);
				else if (r.out_type == TFL_INT8)
					printf("%d %d\n", j, ((const int8_t *)data)[j]);
				else
					printf("%d %.9g\n", j, ((const float *)data)[j]);
		}
		if (top > r.out_n)
			top = r.out_n;
		idx = malloc((size_t)top * sizeof(*idx));
		if (!idx)
			goto out;
		/* top-N by score, the lower index first on a tie */
		for (k = 0; k < top; k++) {
			int best = -1;

			for (j = 0; j < r.out_n; j++) {
				int m, taken = 0;

				for (m = 0; m < k; m++)
					if (idx[m] == j)
						taken = 1;
				if (taken)
					continue;
				if (best < 0 || score_at(&r, data, j) >
						score_at(&r, data, best))
					best = j;
			}
			idx[k] = best;
		}
		if (!raw)
			for (k = 0; k < top; k++) {
				const char *name = NULL;
				int li = idx[k] - off;

				if (labels && li >= 0 && li < nlab)
					name = labels[li];
				if (name)
					printf("  %-40.40s %5.1f%%  (class %d)\n", name,
					       100.0 * score_at(&r, data, idx[k]), idx[k]);
				else
					printf("  class %-34d %5.1f%%\n", idx[k],
					       100.0 * score_at(&r, data, idx[k]));
			}
		free(idx);
	}

	fflush(stdout);
	if (on_npu) {
		if (TF.counted)
			fprintf(stderr, "charsiu: ran on the %s NPU, %.1f ms a picture "
				"(%d of %d operations on the NPU).\n", soc_label(soc),
				r.ms, TF.before - (TF.after - TF.parts), TF.before);
		else
			fprintf(stderr, "charsiu: ran on the %s NPU, %.1f ms a picture.\n",
				soc_label(soc), r.ms);
	} else {
		fprintf(stderr, "charsiu: ran on the CPU, %.1f ms a picture, because "
			"%s.%s\n", r.ms, npu_why,
			details || !tried_npu ? "" : " Run with --details to see why.");
	}
	if (details) {
		fprintf(stderr, "  TensorFlow Lite %s, %s\n", T.Version(), tflib);
		fprintf(stderr, "  SoC: %s (%s)\n", soc, what);
		if (lib[0] && delegate)
			fprintf(stderr, "  NPU delegate: %s, device %s\n", lib, node);
		if (TF.counted)
			fprintf(stderr, "  delegate: %d operations in, %d partition(s) "
				"on the NPU, %d left on the CPU\n", TF.before, TF.parts,
				TF.after - TF.parts);
		fprintf(stderr, "  first run %.1f ms, then the median of %d: %.1f ms; "
			"%d CPU thread(s)\n", r.first_ms, runs, r.ms, threads);
		fprintf(stderr, "  input %dx%d, output %d values (type %d, scale %g, "
			"zero point %d)\n", side, side, r.out_n, r.out_type,
			r.oq.scale, r.oq.zero_point);
		if (tfl_err[0])
			fprintf(stderr, "  TensorFlow Lite said: %s", tfl_err);
		fprintf(stderr, "  what the libraries printed:\n");
		quiet_dump();
	}
	rc = 0;
	run_free(&r);
out:
	/*
	 * The delegate is not destroyed and the libraries are not closed: the
	 * process ends here, and Mesa's teardown has nothing to give back that
	 * exit does not.
	 */
	if (model)
		T.ModelDelete(model);
	free(chw);
	for (i = 0; i < nlab; i++)
		free(labels[i]);
	free(labels);
	return rc;
}

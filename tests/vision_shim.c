// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */
/*
 * A stand-in NPU delegate for tests/vision_cpu.sh: it answers Teflon's two
 * plugin entry points with TensorFlow Lite's own XNNPACK delegate, so the
 * desk can walk charsiu_classify's NPU path -- loading a libteflon-<soc>.so,
 * wrapping its Prepare, counting the operations it took, the "ran on the NPU"
 * line -- without an NPU. VISION_SHIM_TFLITE names the libtensorflowlite_c.so
 * charsiu_classify already opened; dlopen of the same path returns it.
 */
#include <dlfcn.h>
#include <stddef.h>
#include <stdlib.h>

/*
 * TfLiteXNNPackDelegateOptions starts with num_threads and flags; the rest
 * is room for whatever this TensorFlow Lite appends (it is returned through
 * the caller's buffer, so a larger buffer is safe).
 */
struct xnn_opts {
	int num_threads;
	unsigned flags;
	char rest[512];
};
#define XNN_QS8 0x1
#define XNN_QU8 0x2

void *tflite_plugin_create_delegate(char **keys, char **values, size_t n,
				    void (*report)(const char *));
void tflite_plugin_destroy_delegate(void *d);

void *tflite_plugin_create_delegate(char **keys, char **values, size_t n,
				    void (*report)(const char *))
{
	const char *lib = getenv("VISION_SHIM_TFLITE");
	void *h, *(*create)(const struct xnn_opts *);
	struct xnn_opts (*defaults)(void);
	struct xnn_opts o;

	(void)keys; (void)values; (void)n;
	h = lib ? dlopen(lib, RTLD_NOW | RTLD_LOCAL) : NULL;
	*(void **)&create = h ? dlsym(h, "TfLiteXNNPackDelegateCreate") : NULL;
	*(void **)&defaults = h ? dlsym(h, "TfLiteXNNPackDelegateOptionsDefault") : NULL;
	if (!create || !defaults) {
		if (report)
			report("vision_shim: no XNNPACK delegate in TensorFlow Lite");
		return NULL;
	}
	o = defaults();
	o.flags |= XNN_QS8 | XNN_QU8;   /* MobileNet V1 is uint8 */
	return create(&o);
}

void tflite_plugin_destroy_delegate(void *d)
{
	(void)d;
}

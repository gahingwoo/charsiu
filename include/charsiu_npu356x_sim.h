// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * src/npu356x.c's device calls, answered by src/npu356x_sim.c. Included only
 * under CHARSIU_RK356X_SIM (host tests); no production binary has it.
 */
#ifndef CHARSIU_NPU356X_SIM_H
#define CHARSIU_NPU356X_SIM_H

#include "charsiu.h"

struct charsiu_device *sim356x_open(const char *path);
void sim356x_close(struct charsiu_device *dev);
int sim356x_alloc(struct charsiu_device *dev, size_t size, struct charsiu_bo *bo);
void sim356x_free(struct charsiu_device *dev, struct charsiu_bo *bo);
int sim356x_prep(struct charsiu_device *dev, struct charsiu_bo *bo, int64_t ns);
int sim356x_fini(struct charsiu_device *dev, struct charsiu_bo *bo);
int sim356x_submit(struct charsiu_device *dev, const struct charsiu_joblist *jobs, unsigned n);

/* what the simulator saw since the last reset */
struct sim356x_stats {
	unsigned long jobs, tasks, reused, refused;
	unsigned long long weight_bytes, input_bytes, output_bytes;
	unsigned max_queued;          /* jobs waiting at once */
	unsigned max_h, max_n;        /* the tallest and widest task */
};
extern struct sim356x_stats sim356x_stats;

#ifndef SIM356X_IMPL
#define charsiu_open_rk356x sim356x_open
#define charsiu_close       sim356x_close
#define charsiu_bo_alloc    sim356x_alloc
#define charsiu_bo_free     sim356x_free
#define charsiu_bo_prep     sim356x_prep
#define charsiu_bo_fini     sim356x_fini
#define charsiu_submit_jobs sim356x_submit
#endif

#endif

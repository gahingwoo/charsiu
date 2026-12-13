// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * rocket-userspace's RK3588 int8 matmul program as text, in the format of
 * rk3588_emit_dump, so the two can be diffed.
 *
 *   rku_gemm_dump [--f16] M K N
 *
 * --f16 dumps gen_matmul_fp16 (fp16 in, fp32 out, no K accumulation) instead.
 *
 * Built only by tools/rk3588_rku_diff.sh, against a rocket-userspace checkout
 * (its gen_matmul_int8, gen_gemm_int8 before 45b913a, in src/npu_regcmd.c runs with no device: set
 * ROCKET_CHIP=rk3588 so its profile does not depend on the desk's device tree).
 * Same fixed addresses as rk3588_emit_dump. Nothing of it is in charsiu.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "npu_matmul.h"

int main(int argc, char **argv)
{
	static uint64_t words[1024];
	matmul_params_t p = { 0 };
	int rc;

	if (argc == 5 && !strcmp(argv[1], "--f16")) {
		matmul_params_t f = { 0 };

		f.m = (uint16_t)atoi(argv[2]);
		f.k = (uint16_t)atoi(argv[3]);
		f.n = (uint16_t)atoi(argv[4]);
		f.input_dma = 0x10000000;
		f.weights_dma = 0x20000000;
		f.output_dma = 0x30000000;
		f.tasks = words;
		if (gen_matmul_fp16(&f)) {
			fprintf(stderr, "rku_gemm_dump: gen_matmul_fp16 refused\n");
			return 1;
		}
		for (uint32_t i = 0; i < f.task_count; i++)
			printf("%04x %04x %08x\n", (unsigned)(words[i] >> 48),
			       (unsigned)(words[i] & 0xffff),
			       (unsigned)((words[i] >> 16) & 0xffffffffu));
		return 0;
	}
	if (argc != 4) {
		fprintf(stderr, "usage: rku_gemm_dump [--f16] M K N\n");
		return 2;
	}
	p.m = (uint16_t)atoi(argv[1]);
	p.k = (uint16_t)atoi(argv[2]);
	p.n = (uint16_t)atoi(argv[3]);
	p.input_dma = 0x10000000;
	p.weights_dma = 0x20000000;
	p.output_dma = 0x30000000;
	p.tasks = words;
	rc = gen_matmul_int8(&p);
	if (rc) {
		fprintf(stderr, "rku_gemm_dump: gen_matmul_int8 refused M=%s K=%s N=%s (%d)\n",
			argv[1], argv[2], argv[3], rc);
		return 1;
	}
	for (uint32_t i = 0; i < p.task_count; i++)
		printf("%04x %04x %08x\n", (unsigned)(words[i] >> 48),
		       (unsigned)(words[i] & 0xffff),
		       (unsigned)((words[i] >> 16) & 0xffffffffu));
	return 0;
}

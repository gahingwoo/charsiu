// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
/*
 * rocket-userspace's RK3588 int8 matmul program as text, in the format of
 * rk3588_emit_dump, so the two can be diffed.
 *
 *   rku_gemm_dump M K N
 *
 * Built only by tools/rk3588_rku_diff.sh, against a rocket-userspace checkout
 * (MIT; its gen_gemm_int8 in src/npu_regcmd.c runs with no device: set
 * ROCKET_CHIP=rk3588 so its profile does not depend on the desk's device tree).
 * Same fixed addresses as rk3588_emit_dump. Nothing of it is in charsiu.
 */
#include <stdio.h>
#include <stdlib.h>

#include "npu_matmul.h"

int main(int argc, char **argv)
{
	static uint64_t words[1024];
	gemm_params_t p = { 0 };
	int rc;

	if (argc != 4) {
		fprintf(stderr, "usage: rku_gemm_dump M K N\n");
		return 2;
	}
	p.m = (uint16_t)atoi(argv[1]);
	p.k = (uint16_t)atoi(argv[2]);
	p.n = (uint16_t)atoi(argv[3]);
	p.input_iova = 0x10000000;
	p.weights_iova = 0x20000000;
	p.output_iova = 0x30000000;
	p.tasks = words;
	rc = gen_gemm_int8(&p);
	if (rc) {
		fprintf(stderr, "rku_gemm_dump: gen_gemm_int8 refused M=%s K=%s N=%s (%d)\n",
			argv[1], argv[2], argv[3], rc);
		return 1;
	}
	for (uint32_t i = 0; i < p.task_count; i++)
		printf("%04x %04x %08x\n", (unsigned)(words[i] >> 48),
		       (unsigned)(words[i] & 0xffff),
		       (unsigned)((words[i] >> 16) & 0xffffffffu));
	return 0;
}

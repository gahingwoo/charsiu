// SPDX-License-Identifier: GPL-2.0-or-later
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */
/*
 * charsiu_classify's sha256, which decides whether a model may use the NPU,
 * against sha256sum on every length from 0 to 200 bytes (each padding case:
 * the length field in the same block and in the next one) and on 70000 bytes
 * (across the 64 KiB read buffer). The program is included, not linked, to
 * reach its static functions.
 */
#define main classify_main
#include "../tools/charsiu_classify.c"
#undef main

int main(void)
{
	char path[] = "/tmp/vision_sha.XXXXXX", ours[65], ref[128], cmd[160];
	static unsigned char data[70000];
	int fd = mkstemp(path), bad = 0;
	size_t n, lens[202], k = 0, i;

	if (fd < 0)
		return 1;
	close(fd);
	for (i = 0; i < sizeof(data); i++)
		data[i] = (unsigned char)(i * 131 + (i >> 7));
	for (n = 0; n <= 200; n++)
		lens[k++] = n;
	lens[k++] = sizeof(data);
	for (i = 0; i < k; i++) {
		FILE *f = fopen(path, "wb"), *p;

		fwrite(data, 1, lens[i], f);
		fclose(f);
		snprintf(cmd, sizeof(cmd), "sha256sum %s", path);
		p = popen(cmd, "r");
		if (!p || !fgets(ref, sizeof(ref), p)) {
			fprintf(stderr, "vision_sha: sha256sum did not answer\n");
			return 1;
		}
		pclose(p);
		if (sha256_file(path, ours) || strncmp(ours, ref, 64)) {
			fprintf(stderr, "vision_sha: %zu bytes: %s, sha256sum %.64s\n",
				lens[i], ours, ref);
			bad = 1;
		}
	}
	unlink(path);
	printf("vision_sha: %zu lengths, %s\n", k, bad ? "MISMATCH" : "all equal to sha256sum");
	return bad;
}

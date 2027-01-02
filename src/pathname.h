/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Copyright (c) 2027 Jiaxing Hu <gahing@gahingwoo.com> */
/*
 * Where a path's file name starts. Windows takes \ and / alike and a path
 * can hold both; on Linux a \ is a letter of the name like any other.
 */
#ifndef CHARSIU_PATHNAME_H
#define CHARSIU_PATHNAME_H

#include <string.h>

#if defined(_WIN32) && !defined(CHARSIU_BACKSLASH_PATHS)
#define CHARSIU_BACKSLASH_PATHS 1
#endif

/* the last separator, or NULL */
static inline const char *path_sep(const char *p)
{
	const char *s = strrchr(p, '/');
#ifdef CHARSIU_BACKSLASH_PATHS
	const char *b = strrchr(p, '\\');

	if (b && (!s || b > s))
		s = b;
#endif
	return s;
}

/* the name after it, or the whole of p */
static inline const char *path_name(const char *p)
{
	const char *s = path_sep(p);

	return s ? s + 1 : p;
}

#endif

/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com> */
#ifndef CHARSIU_PEERGONE_H
#define CHARSIU_PEERGONE_H

#include <errno.h>
#include <sys/types.h>
#include <sys/socket.h>

/*
 * HAS THE CLIENT HUNG UP. Nothing is written during a prompt or during a reply
 * that is not streamed, so a write failure cannot say so. A client that gave
 * up used to keep the NPU busy to the last token while everyone behind it
 * waited.
 *
 * END OF FILE IS NOT A HANG-UP. A client that half-closes after its request
 * (nc -N, shutdown(SHUT_WR)) reads as end of file and is still waiting for
 * the answer; counting that as gone sent it an empty response. Only a reset
 * or another socket error says the client is gone. A client that closes
 * entirely during a streamed reply is still caught: its first event draws a
 * reset, and the write after that fails. One that closes during a reply that
 * is not streamed now runs to max_tokens, because from here that close and a
 * half-close look the same until something is written.
 *
 * A header so tests/peer_gone.c runs the same code charsiu_serve runs.
 */
static inline int charsiu_peer_gone(int fd)
{
	char c;
	ssize_t r = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);

	if (r == 0) {
		/* end of file first, then a reset from writing to a client
		 * that closed entirely: the peek still says end of file, the
		 * reset is in the pending socket error */
		int err = 0;
		socklen_t el = sizeof(err);

		return getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &el) == 0 && err != 0;
	}
	return r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR;
}

#endif

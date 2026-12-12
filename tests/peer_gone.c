// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
//
// charsiu_peer_gone (src/peergone.h) on real loopback TCP sockets, in every
// state charsiu_serve can meet between a request and its answer. The case it
// got wrong: a client that half-closes after sending (nc -N, shutdown
// SHUT_WR) was counted as gone, and charsiu serve answered it with nothing.
#define _DEFAULT_SOURCE
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <signal.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include "peergone.h"

static int lfd, fails;

static void pair(int *cli, int *srv)
{
	struct sockaddr_in a;
	socklen_t al = sizeof(a);

	getsockname(lfd, (struct sockaddr *)&a, &al);
	*cli = socket(AF_INET, SOCK_STREAM, 0);
	if (connect(*cli, (struct sockaddr *)&a, sizeof(a)) < 0) { perror("connect"); _exit(2); }
	*srv = accept(lfd, NULL, NULL);
}

static void drain(int fd)
{
	char b[256];

	while (recv(fd, b, sizeof(b), MSG_DONTWAIT) > 0) ;
}

static void want(const char *what, int got, int exp)
{
	printf("%s %s: gone=%d\n", got == exp ? "ok  " : "FAIL", what, got);
	if (got != exp) fails++;
}

int main(void)
{
	struct sockaddr_in a = { .sin_family = AF_INET };
	int cli, srv, one = 1;

	signal(SIGPIPE, SIG_IGN);
	a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	lfd = socket(AF_INET, SOCK_STREAM, 0);
	setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	if (bind(lfd, (struct sockaddr *)&a, sizeof(a)) < 0 || listen(lfd, 4) < 0) {
		perror("bind/listen");
		return 2;
	}

	/* a client still connected, request read, waiting */
	pair(&cli, &srv);
	if (write(cli, "GET / HTTP/1.1\r\n\r\n", 18) != 18) return 2;
	usleep(20000); drain(srv);
	want("connected and waiting", charsiu_peer_gone(srv), 0);

	/* the bug: nc -N half-closes after the request and waits for the answer */
	shutdown(cli, SHUT_WR);
	usleep(20000);
	want("half-closed after the request (nc -N)", charsiu_peer_gone(srv), 0);
	/* ... and the answer reaches it */
	if (write(srv, "HTTP/1.1 200 OK\r\n\r\nhi", 21) != 21) want("answer written", 1, 0);
	{
		char b[64];
		ssize_t n;

		usleep(20000);
		n = recv(cli, b, sizeof(b), MSG_DONTWAIT);
		want("the half-closed client reads the answer", n == 21 ? 0 : 1, 0);
	}
	close(cli); close(srv);

	/* a client that resets (closes with unread data, or SO_LINGER 0) */
	pair(&cli, &srv);
	{
		struct linger lg = { .l_onoff = 1, .l_linger = 0 };

		setsockopt(cli, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
	}
	close(cli);
	usleep(20000);
	want("reset by the client", charsiu_peer_gone(srv), 1);
	close(srv);

	/* a client that closed entirely mid-stream: the first event draws a
	 * reset, and after it the check says gone */
	pair(&cli, &srv);
	close(cli);
	usleep(20000);
	if (write(srv, "data: x\n\n", 9) < 0) { /* may already fail */ }
	usleep(20000);
	want("closed, then written to (streamed reply)", charsiu_peer_gone(srv), 1);
	close(srv);

	close(lfd);
	if (fails) { printf("peer_gone: %d FAILED\n", fails); return 1; }
	printf("peer_gone: ok\n");
	return 0;
}

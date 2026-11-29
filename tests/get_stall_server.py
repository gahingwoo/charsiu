#!/usr/bin/env python3
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# get_stall_server.py DIR PORTFILE: an HTTP server that stalls on purpose,
# for tests/get_stall.sh. It serves the files in DIR with range requests,
# and the first path component says how to misbehave:
#
#   /ok/F        serves F
#   /stallN/F    the first N requests for F send 1/4 of what is left, then
#                hold the socket open and send nothing more
#   /dead/F      every request sends the headers and then nothing
#   /outN/F      an outage: the first request for F sends 1/4 of it and
#                resets the connection (curl 56), then the server stops
#                listening for N seconds (curl 7) and serves F after that
#
# A file under 1 MB, an API answer, is always served whole.
#
# The port the system picked is written to PORTFILE.
import http.server
import os
import socket
import struct
import sys
import threading
import time

ROOT = sys.argv[1]
SEEN = {}
LOCK = threading.Lock()
# set by an /outN/ request: the number of seconds to stop listening for
OUTAGE = []
OUTAGE_EV = threading.Event()


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        parts = self.path.split('?', 1)[0].lstrip('/').split('/', 1)
        if len(parts) != 2:
            self.send_error(404)
            return
        mode, name = parts
        path = os.path.join(ROOT, os.path.basename(name))
        if not os.path.isfile(path):
            self.send_error(404)
            return
        data = open(path, 'rb').read()
        start = 0
        rng = self.headers.get('Range', '')
        if rng.startswith('bytes=') and rng[6:].split('-')[0]:
            start = int(rng[6:].split('-')[0])
        if start >= len(data):
            self.send_response(416)
            self.send_header('Content-Range', 'bytes */%d' % len(data))
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        body = data[start:]
        self.send_response(206 if start else 200)
        if start:
            self.send_header('Content-Range', 'bytes %d-%d/%d' % (start, len(data) - 1, len(data)))
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Accept-Ranges', 'bytes')
        self.end_headers()
        with LOCK:
            n = SEEN.get(self.path, 0)
            SEEN[self.path] = n + 1
        stall = False
        reset = False
        if len(data) < 1048576:
            pass
        elif mode.startswith('out') and n == 0:
            body, reset = body[:len(body) // 4], True
        elif mode == 'dead':
            body, stall = b'', True
        elif mode.startswith('stall') and n < int(mode[5:]):
            body, stall = body[:len(body) // 4], True
        try:
            self.wfile.write(body)
            self.wfile.flush()
            if stall:
                time.sleep(600)
            if reset:
                # RST, not FIN: what a router dropping out looks like
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
                self.connection.close()
                self.close_connection = True
                OUTAGE.append(int(mode[3:]))
                OUTAGE_EV.set()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def finish(self):
        try:
            super().finish()
        except (OSError, ValueError):
            pass


class S(http.server.ThreadingHTTPServer):
    daemon_threads = True


srv = S(('127.0.0.1', 0), H)
port = srv.server_address[1]
with open(sys.argv[2] + '.tmp', 'w') as f:
    f.write(str(port))
os.rename(sys.argv[2] + '.tmp', sys.argv[2])
while True:
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    OUTAGE_EV.wait()
    OUTAGE_EV.clear()
    # the outage: nothing listens on the port until it is over
    srv.shutdown()
    srv.server_close()
    time.sleep(OUTAGE.pop())
    srv = S(('127.0.0.1', port), H)

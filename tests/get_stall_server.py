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
#
# A file under 1 MB, an API answer, is always served whole.
#
# The port the system picked is written to PORTFILE.
import http.server
import os
import sys
import threading
import time

ROOT = sys.argv[1]
SEEN = {}
LOCK = threading.Lock()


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
        if len(data) < 1048576:
            pass
        elif mode == 'dead':
            body, stall = b'', True
        elif mode.startswith('stall') and n < int(mode[5:]):
            body, stall = body[:len(body) // 4], True
        try:
            self.wfile.write(body)
            self.wfile.flush()
            if stall:
                time.sleep(600)
        except (BrokenPipeError, ConnectionResetError):
            pass


class S(http.server.ThreadingHTTPServer):
    daemon_threads = True


srv = S(('127.0.0.1', 0), H)
with open(sys.argv[2] + '.tmp', 'w') as f:
    f.write(str(srv.server_address[1]))
os.rename(sys.argv[2] + '.tmp', sys.argv[2])
srv.serve_forever()

#!/usr/bin/env python3
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# get_models_server.py DIR PORTFILE: a plain file server for
# tests/get_models.sh. Range requests, HEAD with Content-Length, and a 416
# for a range past the end, like a CDN. /nolen/F answers HEAD without a
# length, as some servers do. Every GET is appended to DIR/../gets.log, so a
# test can tell "downloaded" from "did not ask".
import http.server
import os
import sys

ROOT = sys.argv[1]
GETS = os.path.join(os.path.dirname(os.path.abspath(ROOT)), "gets.log")


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _file(self):
        p = os.path.join(ROOT, os.path.basename(self.path))
        return p if os.path.isfile(p) else None

    def do_HEAD(self):
        p = self._file()
        if not p:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        if not self.path.startswith("/nolen/"):
            self.send_header("Content-Length", str(os.path.getsize(p)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()

    def do_GET(self):
        with open(GETS, "a") as g:
            g.write(self.path + " " + self.headers.get("Range", "-") + "\n")
        p = self._file()
        if not p:
            self.send_response(404)
            self.end_headers()
            return
        with open(p, "rb") as f:
            data = f.read()
        start = 0
        rng = self.headers.get("Range", "")
        if rng.startswith("bytes="):
            start = int(rng[6:].split("-")[0] or 0)
            if start >= len(data):
                self.send_response(416)
                self.send_header("Content-Range", "bytes */%d" % len(data))
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range",
                             "bytes %d-%d/%d" % (start, len(data) - 1, len(data)))
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        self.wfile.write(data[start:])


s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
with open(sys.argv[2] + ".tmp", "w") as f:
    f.write(str(s.server_address[1]))
os.rename(sys.argv[2] + ".tmp", sys.argv[2])
s.serve_forever()

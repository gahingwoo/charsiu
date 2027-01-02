#!/usr/bin/env python3
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
#
# get_mirror_server.py DIR PORTFILE LOG: Hugging Face and ModelScope for
# tests/get_mirror.sh, by the first part of the path. The files are DIR/F, and F
# may be in a directory.
#
#   /hf/REPO/resolve/main/F     the file, its sha256 in X-Linked-Etag
#   /stall/REPO/resolve/main/F  the same, but a GET sends 1000000 bytes and
#                               then nothing, with the socket left open
#   /ms/api/v1/models/REPO/repo/files     ModelScope's list: the files at the
#                               root, with Recursive=True all of them
#   /ms/models/REPO/resolve/master/F      the file
#   /badms/...                  ModelScope with other bytes than it publishes
#
# A repository called gone/* is on neither. Every request goes to LOG.
import hashlib
import http.server
import json
import os
import sys
import time

ROOT, PORT, LOG = sys.argv[1:4]


def files(deep):
    return sorted(os.path.relpath(os.path.join(d, f), ROOT)
                  for d, _, fs in os.walk(ROOT) for f in fs if deep or d == ROOT)


def read(f):
    f = f.split("/resolve/main/")[-1].split("/resolve/master/")[-1]
    p = os.path.join(ROOT, f)
    if not os.path.isfile(p):
        return None
    with open(p, "rb") as h:
        return h.read()


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def answer(self, body):
        path = self.path.split("?")[0]
        with open(LOG, "a") as g:
            g.write("%s %s %s\n" % (self.command, path, self.headers.get("Range", "-")))
        host, _, rest = path[1:].partition("/")
        if "gone/" in rest:
            return self.fail()
        if rest.endswith("/tree/main"):
            return self.json([{"path": f} for f in files(True)], body)
        if rest.endswith("/repo/files"):
            deep = "Recursive=True" in self.path
            rows = [{"Name": os.path.basename(f), "Path": f, "Sha256": hashlib.sha256(read(f)).hexdigest(),
                      "Size": len(read(f)), "Type": "blob"} for f in files(deep)]
            return self.json({"Code": 200, "Data": {"Files": rows}}, body)
        data = read(rest)
        if data is None:
            return self.fail()
        sha = hashlib.sha256(data).hexdigest()
        if host == "badms":
            data = bytes(len(data))
        start = 0
        rng = self.headers.get("Range", "")
        if rng.startswith("bytes="):
            start = int(rng[6:].split("-")[0] or 0)
        self.send_response(206 if start else 200)
        if start:
            self.send_header("Content-Range", "bytes %d-%d/%d" % (start, len(data) - 1, len(data)))
        self.send_header("Content-Length", str(len(data) - start))
        self.send_header("X-Linked-Etag", '"%s"' % sha)
        self.end_headers()
        if not body:
            return
        if host == "stall":
            if start < 1000000:
                self.wfile.write(data[start:1000000])
                self.wfile.flush()
            time.sleep(60)
            return
        self.wfile.write(data[start:])

    def json(self, obj, body):
        b = json.dumps(obj, separators=(",", ":")).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        if body:
            self.wfile.write(b)

    def fail(self):
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self):
        self.answer(False)

    def do_GET(self):
        self.answer(True)


s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
s.daemon_threads = True
with open(PORT + ".tmp", "w") as f:
    f.write(str(s.server_address[1]))
os.rename(PORT + ".tmp", PORT)
s.serve_forever()

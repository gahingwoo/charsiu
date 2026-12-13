#!/usr/bin/env python3
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
# SPDX-License-Identifier: GPL-2.0
"""
The conversation's input line and its slash menu, typed at on a pty.

    python3 -P tests/slash_menu.py BUILD_DIR [--model FILE] [--show]

Part one needs no model: BUILD_DIR/lineedit_drive is the real editor and the
real command table with nothing behind them, and every line it reads comes
back as "GOT [...]". The screen is kept by a small terminal emulator below,
so what is asserted is what a person would see at 80x24 (and at 34 columns),
not the bytes that happened to be written.

Part two runs BUILD_DIR/charsiu_run on a model, on the CPU: a conversation
driven through the menu, /stats, /save, /clear, /load, /retry, /model, a
reply stopped with Ctrl-C, and the terminal checked after; then the same
model said not to fit the NPU, its plain sentence and /details. It needs a gguf:
--model FILE, CHARSIU_TEST_MODEL, or the desk's Qwen3-0.6B. Without one it
says SKIPPED on its own line rather than passing quietly.

Part three is /image on a model that sees (CHARSIU_TEST_VLM=MODEL:MMPROJ:
PICTURE, or the desk's SmolVLM in ~/charsiu-board), SKIPPED the same way.

--show prints the 80 column screen with the menu open, for a report.
"""

import os
import pty
import select
import signal
import struct
import sys
import tempfile
import termios
import fcntl
import time
import unicodedata

# Q8_0 first: the Q4_0 file is the one that loops in chat on the RK3576
DESK_MODELS = [os.path.expanduser(p) for p in (
    "~/Desktop/charsiu-models-src/ggml-org_Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf",
    "~/Desktop/charsiu-wt-3576/r454-models/Qwen3-0.6B-Q4_0.gguf")]
DESK_MODEL = next((p for p in DESK_MODELS if os.path.exists(p)), DESK_MODELS[0])


# ---------------------------------------------------------------------------
# a terminal, enough of one: the sequences lineedit.c and charsiu_run write
# ---------------------------------------------------------------------------

def cwidth(ch):
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


class Screen:
    def __init__(self, cols, rows):
        self.cols, self.rows = cols, rows
        self.grid = [[" "] * cols for _ in range(rows)]
        self.attr = [[0] * cols for _ in range(rows)]
        self.x = self.y = 0
        self.pending = False       # xterm's deferred wrap at the last column
        self.reverse = 0
        self.scrolled = []         # rows that went off the top
        self.buf = b""

    def scroll(self):
        self.scrolled.append("".join(self.grid[0]).rstrip())
        self.grid.pop(0)
        self.attr.pop(0)
        self.grid.append([" "] * self.cols)
        self.attr.append([0] * self.cols)

    def lf(self):
        if self.y == self.rows - 1:
            self.scroll()
        else:
            self.y += 1

    def put(self, ch):
        w = cwidth(ch)
        if w == 0:
            return
        if self.pending or self.x + w > self.cols:
            self.x = 0
            self.lf()
            self.pending = False
        self.grid[self.y][self.x] = ch
        self.attr[self.y][self.x] = self.reverse
        if w == 2:
            self.grid[self.y][self.x + 1] = ""
            self.attr[self.y][self.x + 1] = self.reverse
        self.x += w
        if self.x >= self.cols:
            self.x = self.cols - 1
            self.pending = True

    def csi(self, params, final):
        n = [int(p) if p.isdigit() else 0 for p in params.split(";")] \
            if params else []
        a = n[0] if n and n[0] else 1
        self.pending = False
        if final == "A":
            self.y = max(0, self.y - a)
        elif final == "B":
            self.y = min(self.rows - 1, self.y + a)
        elif final == "C":
            self.x = min(self.cols - 1, self.x + a)
        elif final == "D":
            self.x = max(0, self.x - a)
        elif final == "H":
            self.y = (n[0] - 1) if n and n[0] else 0
            self.x = (n[1] - 1) if len(n) > 1 and n[1] else 0
        elif final == "J":
            mode = n[0] if n else 0
            if mode == 0:
                for xx in range(self.x, self.cols):
                    self.grid[self.y][xx] = " "
                    self.attr[self.y][xx] = 0
                for yy in range(self.y + 1, self.rows):
                    self.grid[yy] = [" "] * self.cols
                    self.attr[yy] = [0] * self.cols
            elif mode == 2:
                self.grid = [[" "] * self.cols for _ in range(self.rows)]
                self.attr = [[0] * self.cols for _ in range(self.rows)]
        elif final == "K":
            for xx in range(self.x, self.cols):
                self.grid[self.y][xx] = " "
        elif final == "m":
            for p in (n or [0]):
                if p == 0:
                    self.reverse = 0
                elif p == 7:
                    self.reverse = 1

    def feed(self, data):
        self.buf += data
        try:
            text = self.buf.decode("utf-8")
            self.buf = b""
        except UnicodeDecodeError as e:
            text = self.buf[:e.start].decode("utf-8")
            self.buf = self.buf[e.start:]
        i = 0
        while i < len(text):
            ch = text[i]
            if ch == "\x1b":
                if i + 1 < len(text) and text[i + 1] == "[":
                    j = i + 2
                    while j < len(text) and not ("@" <= text[j] <= "~"):
                        j += 1
                    if j >= len(text):
                        self.buf = text[i:].encode() + self.buf
                        return
                    params = text[i + 2:j]
                    if not params.startswith("?"):
                        self.csi(params, text[j])
                    i = j + 1
                    continue
                i += 2
                continue
            if ch == "\r":
                self.x = 0
                self.pending = False
            elif ch == "\n":
                self.lf()
                self.pending = False
            elif ch == "\a":
                pass
            elif ch == "\b":
                self.x = max(0, self.x - 1)
            elif ch >= " ":
                self.put(ch)
            i += 1

    def lines(self):
        return ["".join(r).rstrip() for r in self.grid]

    def text(self):
        return "\n".join(self.lines())

    def history(self):
        return "\n".join(self.scrolled + self.lines())


# ---------------------------------------------------------------------------
# a program on a pty
# ---------------------------------------------------------------------------

class Pty:
    def __init__(self, argv, cols=80, rows=24, env=None):
        self.master, self.slave = pty.openpty()
        fcntl.ioctl(self.slave, termios.TIOCSWINSZ,
                    struct.pack("HHHH", rows, cols, 0, 0))
        self.screen = Screen(cols, rows)
        self.raw = b""
        self.pid = os.fork()
        if self.pid == 0:
            os.setsid()
            fcntl.ioctl(self.slave, termios.TIOCSCTTY, 0)
            for fd in (0, 1, 2):
                os.dup2(self.slave, fd)
            os.close(self.master)
            os.execve(argv[0], argv, env or os.environ)
        self.status = None
        self.sent_at = 0

    def pump(self, timeout):
        r, _, _ = select.select([self.master], [], [], timeout)
        if not r:
            return False
        try:
            d = os.read(self.master, 65536)
        except OSError:
            return False
        if not d:
            return False
        self.raw += d
        self.screen.feed(d)
        return True

    def settle(self, quiet=0.15, limit=5.0):
        end = time.time() + limit
        while time.time() < end:
            if not self.pump(quiet):
                return

    def wait_for(self, what, limit=30.0, where="raw"):
        end = time.time() + limit
        while time.time() < end:
            # only what came after the last thing typed, so a reply's
            # "tok/s" or a prompt from before does not satisfy it
            hay = self.raw[self.sent_at:].decode("utf-8", "replace") \
                .replace("\r\n", "\n") if where == "raw" \
                else self.screen.text()
            if what in hay:
                return True
            self.pump(0.2)
        raise AssertionError("waited %.0fs for %r; screen:\n%s"
                             % (limit, what, self.screen.text()))

    def send(self, s, settle=True):
        self.sent_at = len(self.raw)
        os.write(self.master, s.encode() if isinstance(s, str) else s)
        if settle:
            self.settle()

    def finish(self, limit=10.0):
        end = time.time() + limit
        while time.time() < end:
            self.pump(0.1)
            pid, st = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                self.status = st
                while self.pump(0.05):
                    pass
                return st
        os.kill(self.pid, signal.SIGKILL)
        os.waitpid(self.pid, 0)
        raise AssertionError("did not exit; screen:\n" + self.screen.text())

    def cooked(self):
        """Is the terminal back the way a shell wants it?"""
        lf = termios.tcgetattr(self.slave)[3]
        return bool(lf & termios.ECHO) and bool(lf & termios.ICANON) and \
            bool(lf & termios.ISIG)

    def close(self):
        for fd in (self.master, self.slave):
            try:
                os.close(fd)
            except OSError:
                pass


def term_env(**kw):
    e = dict(os.environ)
    e["TERM"] = "xterm-256color"
    e.pop("CHARSIU_PLAIN", None)
    e.update(kw)
    return e


FAILS = []


def check(cond, what, screen=None):
    if cond:
        print("  ok    " + what)
    else:
        print("  FAIL  " + what)
        if screen is not None:
            print("        screen:\n" + "\n".join(
                "        |" + l for l in screen.lines()))
        FAILS.append(what)


def menu_rows(screen):
    """The menu: the rows under the cursor's row that look like its rows."""
    return [l for l in screen.lines()[screen.y + 1:]
            if l.startswith("> /") or l.startswith("  /")]


# ---------------------------------------------------------------------------
# part one: the editor
# ---------------------------------------------------------------------------

def part_one(build, show):
    drive = os.path.join(build, "lineedit_drive")
    tmp = tempfile.mkdtemp(prefix="slash_menu.")
    for n in ("alpha-0.5B-Q4_0.gguf", "beta-1B-Q4_0.gguf",
              "mmproj-alpha-0.5B-Q4_0.gguf"):
        with open(os.path.join(tmp, n), "wb") as f:
            f.write(b"GGUF" + b"\0" * (3 << 20))
    model = os.path.join(tmp, "alpha-0.5B-Q4_0.gguf")
    env = term_env(CHARSIU_MODELS=tmp, CHARSIU_SYS_MODELS=tmp)

    print("lineedit_drive at 80x24")
    p = Pty([drive, model], 80, 24, env)
    p.wait_for("> ")
    p.settle()
    check("editor=1" in p.screen.text(), "the editor is on, on a terminal")

    # "/" alone opens the menu, at most eight rows, the first highlighted
    p.send("/")
    rows = menu_rows(p.screen)
    check(1 <= len(rows) <= 8, "'/' opens a menu of 1-8 rows (%d)" % len(rows),
          p.screen)
    check(any(l.startswith("> /help") for l in p.screen.lines()),
          "the first row is /help, highlighted", p.screen)
    hl = [y for y in range(p.screen.rows)
          if p.screen.lines()[y].startswith("> /help")]
    check(hl and p.screen.attr[hl[0]][2] == 1,
          "the highlighted row is in reverse video", p.screen)
    check("/image" in p.screen.text(),
          "/image is offered: an mmproj sits beside this model", p.screen)
    check(all(len(l) < 80 for l in p.screen.lines()),
          "no menu row reaches the last column", p.screen)

    # "/mo" filters to /model and /models
    p.send("mo")
    rows = menu_rows(p.screen)
    labels = [r[2:].split()[0] for r in rows]
    check(labels == ["/model", "/models"],
          "'/mo' filters to /model, /models (%s)" % labels, p.screen)
    check("switch to another model" in p.screen.text(),
          "each row has its one-line description", p.screen)
    if show:
        print("\n---- the screen at 80x24 after typing /mo ----")
        for l in p.screen.lines():
            print("|" + l)
        print("---- end ----\n")
    shot = p.screen.text()

    # Down moves the highlight, Tab completes, Enter on a full command runs
    p.send("\x1b[B")
    check(any(l.startswith("> /models") for l in p.screen.lines()),
          "Down moves the highlight to /models", p.screen)
    p.send("\t")
    check("> /models" in p.screen.lines()[p.screen.y],
          "Tab completes the line to /models", p.screen)
    p.send("\r")
    p.wait_for("CMD 1")
    check("GOT [/models]" in p.raw.decode() and
          "beta-1B-Q4_0.gguf" in p.screen.history() and
          "mmproj-alpha" not in p.screen.history(),
          "Enter runs /models: both models listed, the tower not",
          p.screen)

    # Enter on a partial command completes it and does not run it
    n_got = p.raw.count(b"GOT [")
    p.send("/he")
    p.send("\r")
    check(p.raw.count(b"GOT [") == n_got and
          p.screen.lines()[p.screen.y].startswith("> /help"),
          "Enter on '/he' completes to /help without running it", p.screen)
    p.send("\r")
    p.wait_for("CMD 1")
    check("GOT [/help]" in p.raw.decode() and
          "Commands (type / to see them" in p.screen.history(),
          "a second Enter runs /help", p.screen)
    check("/details" in p.screen.history(), "/help lists /details", p.screen)

    # /details with nothing behind it says so
    n_cmd = p.raw.count(b"CMD 1")
    p.send("/det")
    check(any(l.startswith("> /details") for l in p.screen.lines()),
          "'/det' offers /details in the menu", p.screen)
    p.send("\r")
    p.send("\r")
    p.wait_for("no technical lines were recorded", 10)
    check(p.raw.count(b"CMD 1") > n_cmd,
          "/details with no model loaded: nothing recorded, said so",
          p.screen)

    # Esc closes the menu, and erases it
    p.send("/s")
    check(len(menu_rows(p.screen)) >= 2, "'/s' shows /set /stats /save",
          p.screen)
    p.send("\x1b")
    time.sleep(0.1)
    p.settle()
    check(len(menu_rows(p.screen)) == 0 and
          p.screen.lines()[p.screen.y].startswith("> /s"),
          "Esc closes the menu and leaves the line", p.screen)
    p.send("\x15")   # Ctrl-U

    # the arguments of /model: model names, filtered; Enter completes, runs
    p.send("/model ")
    names = [l for l in p.screen.lines() if "Q4_0.gguf" in l]
    check(len(names) == 2, "'/model ' lists the two models", p.screen)
    p.send("b")
    p.send("\r")
    check(p.screen.lines()[p.screen.y].startswith("> /model beta-1B-Q4_0"),
          "Enter on '/model b' completes the name", p.screen)
    p.send("\r")
    p.wait_for("MODEL beta-1B-Q4_0.gguf")
    check(True, "a second Enter restarts the program on beta (exec)")
    p.wait_for("> ")
    p.settle()

    # Chinese: typed, edited in the middle, never split, two columns each
    p.send("你好世界")
    cur = p.screen.lines()[p.screen.y]
    check(cur.startswith("> 你好世界") and p.screen.x == 10,
          "four CJK characters take eight columns (cursor at %d)"
          % p.screen.x, p.screen)
    p.send("\x1b[D\x1b[D")
    check(p.screen.x == 6, "Left twice steps over two whole characters "
          "(cursor at %d)" % p.screen.x, p.screen)
    p.send("X\x7f\x7f")
    p.send("\r")
    p.wait_for("GOT [")
    check("GOT [你世界]" in p.raw.decode(),
          "insert and two Backspaces in the middle: one whole character "
          "each", p.screen)

    # a CJK line longer than the terminal wraps on a character
    long = "汉字" * 45          # 90 characters, 180 columns
    p.send(long)
    rows = [l for l in p.screen.lines() if "汉" in l]
    check(len(rows) == 3 and all(len(r) * 2 <= 82 for r in rows),
          "180 columns of CJK wrap onto three rows whole", p.screen)
    p.send("\r")
    p.wait_for("GOT [" + long + "]")
    check(True, "and come back byte for byte")

    # a path is a message: no menu row matches, Enter sends it, and the
    # command table hands it back as text (CMD 0), not "not a command"
    p.send("/usr/lib")
    check(len(menu_rows(p.screen)) == 0, "'/usr/lib' opens no menu", p.screen)
    p.send("\r")
    p.wait_for("CMD 0")
    check("GOT [/usr/lib]" in p.raw.decode() and
          "not a command" not in p.raw[p.sent_at:].decode(),
          "'/usr/lib' is a message, not a command", p.screen)

    # a lead byte with no continuation: the byte after it is given back,
    # not eaten -- the Enter still sends, the paste still ends
    p.send(b"ok\xe9\r")
    p.wait_for("GOT [ok]")
    check(True, "a stray lead byte before Enter: dropped, Enter kept")
    p.send(b"\x1b[200~ab\xe9\x1b[201~")
    p.send("x\r")
    p.wait_for("GOT [abx]")
    check(True, "a stray lead byte before the paste's end: paste mode ends")

    # editing keys
    p.send("hello world")
    p.send("\x17")                   # Ctrl-W
    p.send("\x01X\x05Y")             # Ctrl-A X Ctrl-E Y
    p.send("\x1b[H\x1b[3~")          # Home, Delete
    p.send("\r")
    p.wait_for("GOT [hello Y]")
    check(True, "Ctrl-W, Ctrl-A, Ctrl-E, Home, Delete")
    p.send("abc\x1b[D\x0b\r")       # Left, Ctrl-K
    p.wait_for("GOT [ab]")
    check(True, "Ctrl-K deletes to the end")

    # history
    p.send("\x1b[A")
    check(p.screen.lines()[p.screen.y].startswith("> ab"),
          "Up brings back the last line", p.screen)
    p.send("\x1b[A\x1b[A\x1b[B")
    check(p.screen.lines()[p.screen.y].startswith("> hello Y"),
          "Up, Up, Down walks it", p.screen)
    p.send("\x15")

    # a paste of several lines is one message
    p.send("\x1b[200~first line\rsecond line\x1b[201~")
    check(any(l.startswith("  second line") for l in p.screen.lines()),
          "a bracketed paste shows its second line under the first",
          p.screen)
    p.send("\r")
    p.wait_for("GOT [first line\nsecond line]")
    check(True, "and is sent as one message with the newline in it")
    p.send(b"one\rtwo\rthree")       # no bracketed paste: one write
    p.send("\r")
    p.wait_for("GOT [one\ntwo\nthree]")
    check(True, "an unbracketed paste is one message too")

    # Ctrl-C clears a line; on an empty line it leaves, terminal restored
    p.send("some text\x03")
    check(p.screen.lines()[p.screen.y].rstrip() == ">",
          "Ctrl-C clears a line being typed", p.screen)
    check(not p.cooked(), "(the terminal is raw while reading)")
    p.send("\x03")
    p.wait_for("INTERRUPT")
    p.finish()
    check(p.cooked(), "Ctrl-C on an empty line leaves, terminal restored")
    p.close()

    # SIGTERM while raw puts the terminal back
    p = Pty([drive, model], 80, 24, env)
    p.wait_for("> ")
    p.send("/")
    os.kill(p.pid, signal.SIGTERM)
    st = p.finish()
    check(os.WIFSIGNALED(st) and os.WTERMSIG(st) == signal.SIGTERM and
          p.cooked(), "SIGTERM mid-menu: dies of it, terminal restored")
    p.close()

    # /bye
    p = Pty([drive, model], 80, 24, env)
    p.wait_for("> ")
    p.send("/by\r")
    check(p.screen.lines()[p.screen.y].startswith("> /bye"),
          "'/by' Enter completes to /bye", p.screen)
    p.send("\r")
    p.finish()
    check(p.cooked() and "CMD 2" in p.raw.decode(), "/bye leaves")
    p.close()

    # narrow: 34 columns, rows cut to fit, no wrap
    print("lineedit_drive at 34x12")
    p = Pty([drive, model], 34, 12, env)
    p.wait_for("> ")
    p.send("/")
    rows = menu_rows(p.screen)
    check(1 <= len(rows) <= 8 and all(len(l) <= 33 for l in rows),
          "at 34 columns every menu row fits in 33", p.screen)
    p.send("\x1b\x15")
    p.send("你" * 20)
    rows = [l for l in p.screen.lines() if "你" in l]
    check(len(rows) == 2, "40 columns of CJK wrap to two rows at 34",
          p.screen)
    p.send("\x15\x04")
    p.wait_for("EOF")
    p.finish()
    check(p.cooked(), "Ctrl-D on an empty line leaves")
    p.close()

    # dumb terminal and CHARSIU_PLAIN: the plain prompt, no escapes at all
    for name, e in (("TERM=dumb", term_env(TERM="dumb", CHARSIU_MODELS=tmp)),
                    ("CHARSIU_PLAIN=1", term_env(CHARSIU_PLAIN="1",
                                                 CHARSIU_MODELS=tmp))):
        p = Pty([drive, model], 80, 24, e)
        p.wait_for("> ")
        p.send("/mo\r")
        p.wait_for("GOT [/mo]")
        p.send("\x04")
        p.finish()
        check(b"\x1b" not in p.raw and b"editor=0" in p.raw,
              "%s: plain line input, not one escape written" % name)
        p.close()

    # a pipe: exactly fgets
    import subprocess
    r = subprocess.run([drive, model], input=b"hello\n/bye\n",
                       capture_output=True, env=env, timeout=20)
    check(r.stdout == b"MODEL alpha-0.5B-Q4_0.gguf editor=0\n\n> GOT [hello]"
          b"\n\n> GOT [/bye]\nCMD 2\n",
          "piped stdin reads as before, no escapes", None)
    return shot


# ---------------------------------------------------------------------------
# part two: a conversation on a model
# ---------------------------------------------------------------------------

def part_two(build, model, show=False):
    run = os.path.join(build, "charsiu_run")
    tmp = tempfile.mkdtemp(prefix="slash_chat.")
    a = os.path.join(tmp, "qa.gguf")
    b = os.path.join(tmp, "qb.gguf")
    os.symlink(os.path.abspath(model), a)
    os.symlink(os.path.abspath(model), b)
    env = term_env(CHARSIU_MODELS=tmp, CHARSIU_SYS_MODELS=tmp,
                   CHARSIU_NPU="0", CHARSIU_THREADS="3")
    print("charsiu_run on %s at 80x24 (CPU)" % os.path.basename(model))
    p = Pty([run, a, "-i", "-n", "12", "-c", "1024", "-t", "3"], 80, 24, env)
    p.wait_for("> ", 120)
    p.settle()
    check("or / for the commands" in p.screen.text(),
          "the banner says / opens the commands", p.screen)

    p.send("/")
    check(any(l.startswith("> /help") for l in p.screen.lines()) and
          "/image" not in p.screen.text(),
          "'/' opens the menu; no /image for a model that does not see",
          p.screen)
    if show:
        print("\n---- charsiu_run at 80x24 after typing / ----")
        for l in p.screen.lines():
            print("|" + l)
        print("---- end ----\n")
    p.send("mo")
    if show:
        print("\n---- charsiu_run at 80x24 after typing /mo ----")
        for l in p.screen.lines():
            print("|" + l)
        print("---- end ----\n")
    p.send("\x15")

    p.send("Name one colour.\r")
    p.wait_for("tok/s,", 120)
    check(True, "a message gets a reply")

    p.send("/usr/lib\r")
    p.wait_for("tok/s,", 120)
    check("not a command" not in p.raw[p.sent_at:].decode("utf-8", "replace"),
          "'/usr/lib' goes to the model as a message", p.screen)
    p.send("/clear\r")
    p.wait_for("a new conversation", 20)
    p.send("Name one colour.\r")
    p.wait_for("tok/s,", 120)

    p.send("/sta\r\r")
    p.wait_for("last reply", 20)
    check("tok/s" in p.screen.text() and "of 1024 tokens used"
          in p.screen.text(), "/stats: the last reply's speed and the "
          "context", p.screen)

    save = os.path.join(tmp, "chat.txt")
    p.send("/save " + save + "\r")
    p.wait_for("2 messages saved", 20)
    body = open(save).read()
    check("--- user\nName one colour.\n--- assistant\n" in body,
          "/save writes the conversation", None)

    p.send("/retry\r")
    p.wait_for("/set temp 0.7 varies it", 20)
    p.wait_for("tok/s,", 120)
    p.settle()
    hist = p.screen.history()
    # greedy: the reply again, the same text
    first = body.split("--- assistant\n", 1)[1].strip()
    check(hist.count(first.splitlines()[0][:30]) >= 2,
          "/retry answers the same message again (greedy: same text)",
          p.screen)

    p.send("/clear\r")
    p.wait_for("a new conversation", 20)
    p.send("/load " + save + "\r")
    p.wait_for("2 messages loaded", 20)
    check(True, "/clear, then /load reads it back")
    p.send("/set temp 0.5\r")
    p.wait_for("[temp 0.5]", 20)
    p.send("/set\r")
    p.wait_for("top-p    0.9", 20)
    check("temp     0.5" in p.screen.history(), "/set changes and shows "
          "the settings", p.screen)
    p.send("/set temp 0\r")
    p.wait_for("[temp 0, greedy]", 20)

    # a reply stopped with Ctrl-C: the reply stops, the conversation goes on
    p.send("/set context 2048\r")
    p.wait_for("starting again with a 2048", 20)
    p.wait_for("Type a message", 120)
    p.wait_for("> ", 120)
    p.settle()
    p.send("/stats\r")
    p.wait_for("of 2048 tokens used", 20)
    check(True, "/set context starts again with -c 2048")

    p.send("用中文说一个颜色。\r")
    p.wait_for("tok/s,", 120)
    check(True, "a Chinese message gets a reply")

    p.send("/model qb\r")
    p.wait_for("loading qb.gguf", 20)
    p.wait_for("Type a message", 120)
    p.wait_for("> ", 120)
    p.settle()
    p.send("/stats\r")
    p.wait_for("model        qb.gguf", 20)
    check(True, "/model qb restarts on the other model")

    p.send("/bye\r")
    st = p.finish(30)
    check(os.WIFEXITED(st) and p.cooked(), "/bye leaves, terminal restored")
    p.close()

    # no -n: a reply runs until the model is done, which a story is not
    # for a while -- long enough for Ctrl-C to land in the middle of it
    p = Pty([run, a, "-i", "-c", "512", "-t", "3"], 80, 24, env)
    p.wait_for("> ", 120)
    p.settle()
    # settle=False: settle() waits for 0.15 s of quiet, which a streaming
    # reply never gives, so it took its whole 5 s limit and the Ctrl-C
    # landed at 7 s -- after the end of the reply on a desk that fills the
    # 512 positions in 6 s
    p.send("Write a long story about a lighthouse keeper and the sea.\r",
           settle=False)
    p.wait_for("Write a long story", 10)
    time.sleep(2.0)
    p.send("\x03", settle=False)
    p.wait_for("[stopped]", 60)
    p.wait_for("> ", 20)
    p.settle()
    check(os.waitpid(p.pid, os.WNOHANG)[0] == 0,
          "Ctrl-C during a reply stops it ([stopped]), the program runs on",
          p.screen)
    p.send("\x03")
    st = p.finish(30)
    check(os.WIFEXITED(st) and p.cooked(),
          "Ctrl-C on an empty prompt leaves; terminal restored (rc %s)"
          % (os.WEXITSTATUS(st) if os.WIFEXITED(st) else st))
    p.close()


# ---------------------------------------------------------------------------
# part two and a half: a model too big for the NPU, said plainly, /details
# ---------------------------------------------------------------------------

def part_details(build, model):
    """
    The memory budget on the desk: CHARSIU_MEM_AVAIL_MB stands in for
    MemAvailable and the planner sends the model to the CPU before any device
    is opened, so CHARSIU_NPU=1 runs here. A conversation sees the plain
    sentence and not the technical line; /details prints the technical line.
    """
    run = os.path.join(build, "charsiu_run")
    env = term_env(CHARSIU_NPU="1", CHARSIU_NPU_QUANT="1", CHARSIU_SOC="rk3576",
                   CHARSIU_MEM_AVAIL_MB="1500", CHARSIU_THREADS="3")
    for k in ("CHARSIU_DIAG", "CHARSIU_DETAILS", "CHARSIU_MEM_VERBOSE"):
        env.pop(k, None)
    print("charsiu_run on %s, 1500 MB said to be free, -c 4096 (CPU)"
          % os.path.basename(model))
    p = Pty([run, model, "-i", "-n", "4", "-c", "4096", "-t", "3"], 80, 24, env)
    p.wait_for("> ", 180)
    p.settle()
    # the raw stream, not the screen: an 80 column wrap splits words
    hist = p.raw.decode("utf-8", "replace")
    flat = hist
    check("too big for the NPU here" in flat and "/details shows why" in flat,
          "the load says it plainly and points at /details", p.screen)
    check("With /set context" in flat,
          "... and offers a context that would fit, as a chat command",
          p.screen)
    check("charsiu: memory: " not in hist and "MB is available" not in hist,
          "the technical line is not shown", p.screen)
    p.send("/details\r")
    p.wait_for("Technical details of this load", 20)
    p.settle()
    flat = p.raw[p.sent_at:].decode("utf-8", "replace")
    check("charsiu: memory: " in flat and "(rk3576)" in flat and
          "CHARSIU_MEM_BUDGET=0" in flat,
          "/details prints the memory plan's technical line", p.screen)
    p.send("/bye\r")
    st = p.finish(30)
    check(os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0 and p.cooked(),
          "/bye leaves cleanly")
    p.close()


# ---------------------------------------------------------------------------
# part three: /image on a model that sees
# ---------------------------------------------------------------------------

DESK_VLM = os.path.expanduser("~/charsiu-board")


def part_three(build, vlm, mmproj, picture):
    run = os.path.join(build, "charsiu_run")
    env = term_env(CHARSIU_NPU="0", CHARSIU_THREADS="3")
    print("charsiu_run on %s with /image (CPU)" % os.path.basename(vlm))
    p = Pty([run, vlm, "--mmproj", mmproj, "-i", "-n", "12", "-c", "2048",
             "-t", "3"], 80, 24, env)
    p.wait_for("> ", 180)
    p.settle()
    p.send("/im")
    check(any(l.startswith("> /image FILE") for l in p.screen.lines()),
          "/image is in the menu for a model with its tower", p.screen)
    p.send("\x15")
    p.send("/image " + picture + " What is in this picture?\r")
    p.wait_for("tok/s,", 600)
    check(True, "/image FILE QUESTION gets a reply")
    # the next turn is plain text and batched: this is where a double
    # free in batch_layers used to abort the conversation
    p.send("Say it again in three words.\r")
    p.wait_for("tok/s,", 300)
    check(True, "a text turn after the picture")
    p.send("/image " + picture + "\r")
    p.wait_for("the next message asks about it", 600)
    p.send("What colour is the background?\r")
    p.wait_for("tok/s,", 600)
    check(True, "/image FILE alone, then the next message asks about it")
    p.send("/retry\r")
    p.wait_for("tok/s,", 600)
    check(True, "/retry on a turn with a picture")
    p.send("/bye\r")
    st = p.finish(30)
    check(os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0 and p.cooked(),
          "/bye leaves cleanly")
    p.close()


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    build = sys.argv[1]
    show = "--show" in sys.argv
    model = os.environ.get("CHARSIU_TEST_MODEL") or (
        DESK_MODEL if os.path.exists(DESK_MODEL) else None)
    if "--model" in sys.argv:
        model = sys.argv[sys.argv.index("--model") + 1]
    part_one(build, show)
    if "--no-model" in sys.argv:
        print("slash_menu: part two SKIPPED (--no-model)")
    elif model and os.path.exists(model):
        part_two(build, model, show)
        part_details(build, model)
    else:
        print("slash_menu: part two SKIPPED, no model "
              "(CHARSIU_TEST_MODEL=FILE runs it)")
    vlm = os.environ.get("CHARSIU_TEST_VLM", "")
    if vlm:
        vlm = vlm.split(":")
    elif os.path.exists(os.path.join(DESK_VLM, "smolvlm.gguf")):
        vlm = [os.path.join(DESK_VLM, n) for n in
               ("smolvlm.gguf", "mmproj.gguf", "logo.png")]
    if "--no-model" in sys.argv:
        print("slash_menu: part three SKIPPED (--no-model)")
    elif len(vlm) == 3 and all(os.path.exists(f) for f in vlm):
        part_three(build, *vlm)
    else:
        print("slash_menu: part three SKIPPED, no model that sees "
              "(CHARSIU_TEST_VLM=MODEL:MMPROJ:PICTURE runs it)")
    if FAILS:
        print("slash_menu: %d FAILED" % len(FAILS))
        return 1
    print("slash_menu: all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

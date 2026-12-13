#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
"""
Replay a speculation policy against a dumped greedy history.

  tools/spec_replay.py DUMP T_PLAIN T_W2 T_W4 T_W6 [POLICY ...]

DUMP is what CHARSIU_SPEC_DUMP=FILE writes (n_prompt, then the ids). Greedy
decides every token and the prompt-lookup drafter reads only the history, so
which drafts a pass would carry and how many of them greedy accepts are
fixed by the dump; only the cost of a step and of a pass at each width are
needed to price a policy. The costs are constants here (ms): what the board
measured, or what a plan wants to ask about.

POLICY is k1..k5 (forced k, as CHARSIU_SPEC=k), auto (the policy in llama.c
as it is), or one of the variants below. Prints, per policy, the counts the
runner's [spec ...] line prints and the modelled time and tok/s, so the
forced arms can be checked against a board log to the count before the
model is believed.

The C policy is ported line for line in Auto; keep the two in step.
"""
import sys

DECAY, PRIOR_N, EWMA, SLOPE0 = 0.9, 1.0, 0.125, 0.35
BACKOFF0, BACKOFF_MAX, LEDGER_CAP = 8, 256, 1.0


def wi_of(d):
    n = 1 + d
    n += n & 1
    return n // 2 - 1


def draft(hist, k, ngram=3):
    n = len(hist)
    for ng in range(ngram, 0, -1):
        if n < ng + 1:
            continue
        pat = hist[n - ng:]
        for i in range(n - ng - 1, -1, -1):
            if hist[i:i + ng] == pat:
                avail = n - (i + ng)
                d = min(avail, k)
                return hist[i + ng:i + ng + d]
    return []


class Auto:
    """llama.c's policy. Variants change one rule each, named in `name`."""

    def __init__(self, k, name="auto", backoff=True, probe_narrow=True,
                 tolerate=0.0, full=False):
        self.k, self.name, self.full = k, name, full
        self.backoff_on, self.probe_narrow = backoff, probe_narrow
        # tolerate: the ledger may go this many plain steps negative
        # before a stop (0 is llama.c's rule)
        self.tolerate = tolerate
        self.t_plain, self.n_tplain = 0.0, 0
        self.t_ver, self.n_tver = [0.0] * 3, [0] * 3
        self.reach, self.hit = [0.0] * 5, [0.0] * 5
        self.sh, self.sh_i = [], 0
        self.backoff, self.backoff_left, self.ledger = BACKOFF0, 0, 0.0
        self.n_nodraft = self.n_gate = self.n_hold = self.n_stops = 0

    @staticmethod
    def _mean(v, n, x):
        if n == 1:
            v = x
        elif n > 1:
            v += EWMA * (x - v)
        return v, n + 1

    def alpha(self, i):
        return (self.hit[i] + 0.5 * PRIOR_N) / (self.reach[i] + PRIOR_N)

    def obs(self, i, ok):
        self.reach[i] = DECAY * self.reach[i] + 1.0
        self.hit[i] = DECAY * self.hit[i] + (1.0 if ok else 0.0)

    def feed(self, x):
        if not self.sh:
            return
        if self.sh[self.sh_i] == x:
            self.obs(self.sh_i, 1)
            self.sh_i += 1
            if self.sh_i == len(self.sh):
                self.sh = []
        else:
            self.obs(self.sh_i, 0)
            self.sh = []

    def tver(self, wi):
        if self.n_tver[wi] >= 2:
            return self.t_ver[wi]
        lo = next((j for j in range(wi - 1, -1, -1) if self.n_tver[j] >= 2), -1)
        hi = next((j for j in range(wi + 1, 3) if self.n_tver[j] >= 2), -1)
        if lo >= 0 and hi >= 0:
            x0, x1 = 2.0 * (lo + 1), 2.0 * (hi + 1)
            return self.t_ver[lo] + (self.t_ver[hi] - self.t_ver[lo]) * \
                (2.0 * (wi + 1) - x0) / (x1 - x0)
        if lo >= 0:
            return self.t_ver[lo]
        if hi >= 0:
            return self.t_plain + (self.t_ver[hi] - self.t_plain) * \
                (2.0 * (wi + 1) - 1.0) / (2.0 * (hi + 1) - 1.0)
        return self.t_plain * (1.0 + SLOPE0 * (2.0 * (wi + 1) - 1.0))

    def policy(self, d):
        if self.n_tplain < 2:
            return 0
        wmax = 2
        if self.probe_narrow:
            wmax = 0
            while wmax < 2 and self.n_tver[wmax] >= 2:
                wmax += 1
        best, e, p, bd = 0.0, 1.0, 1.0, 0
        for dd in range(1, d + 1):
            if wi_of(dd) > wmax:
                break
            p *= self.alpha(dd - 1)
            e += p
            t = self.tver(wi_of(dd))
            r = e / max(t, 1e-6)
            if r > best:
                best, bd = r, dd
        if best * self.t_plain <= 1.0:
            return 0
        if self.full and wi_of(d) <= wmax:
            # every draft the lookup has, when that pass also beats plain
            t = self.tver(wi_of(d))
            if e / max(t, 1e-6) * self.t_plain > 1.0:
                return d
        return bd

    def choose(self, nd):
        if self.backoff_left > 0:
            self.backoff_left -= 1
            self.n_hold += 1
            return 0
        if not nd:
            self.n_nodraft += 1
            return 0
        d = self.policy(nd)
        if not d:
            self.n_gate += 1
        return d

    def after_plain(self, dt, drafts, tok):
        self.t_plain, self.n_tplain = self._mean(self.t_plain, self.n_tplain, dt)
        if not self.sh and drafts:
            self.sh, self.sh_i = list(drafts), 0
        self.feed(tok)

    def after_pass(self, d, a, out, dt):
        wi = wi_of(d)
        cold = self.n_tver[wi] == 0
        self.t_ver[wi], self.n_tver[wi] = self._mean(self.t_ver[wi],
                                                     self.n_tver[wi], dt)
        cap = LEDGER_CAP * self.t_plain
        gain = len(out) * self.t_plain - dt
        for i in range(a):
            self.obs(i, 1)
        if a < d:
            self.obs(a, 0)
        for x in out:
            self.feed(x)
        if cold or not self.backoff_on:
            return
        self.ledger = min(self.ledger + gain, cap)
        if gain < 0.0 and self.ledger < -self.tolerate * self.t_plain:
            self.backoff_left = self.backoff
            self.n_stops += 1
            self.backoff = min(self.backoff * 2, BACKOFF_MAX)
            self.ledger = 0.0
        elif self.ledger >= cap:
            self.backoff = BACKOFF0


class Forced:
    def __init__(self, k):
        self.k, self.name = k, "k%d" % k

    def choose(self, nd):
        return nd

    def after_plain(self, dt, drafts, tok):
        pass

    def after_pass(self, d, a, out, dt):
        pass


JUNK = float(__import__("os").environ.get("JUNK", "0"))
RNG = __import__("random").Random(1)


def run(pol, hist0, gen, n_gen, cost, cold=1.0):
    """gen: the greedy continuation (ids after the prompt). The runner
    prints the first generated token from the prefill and then calls the
    step with it; the step commits until n_gen tokens are out."""
    t_plain, tv = cost[0], cost[1:]
    RNG.seed(1)
    hist = list(hist0)
    pos = 0                     # index into gen of the token `tok`
    produced = 1                # the first token came from the prompt
    passes = plain = drafted = accepted = committed = 0
    ms = 0.0
    seen_plain, seen_w = False, [False] * 3
    while produced <= n_gen and pos + 1 < len(gen):
        tok = gen[pos]
        hist.append(tok)
        dr = draft(hist, pol.k)
        if JUNK > 0.0:
            # a weaker drafter on the same text: each draft spoiled with
            # probability JUNK (1 is the junk control), the same for
            # every policy because the generator is reseeded a run
            dr = [-1 if RNG.random() < JUNK else x for x in dr]
        nd = len(dr)
        d = pol.choose(nd)
        if d == 0:
            dt = t_plain * (cold if not seen_plain else 1.0)
            seen_plain = True
            out = [gen[pos + 1]]
            ms += dt
            pol.after_plain(dt, dr, out[0])
            passes += 1
            plain += 1
            pos += 1
            produced += 1
            continue
        dr = dr[:d]
        a = 0
        while a < d and pos + 1 + a < len(gen) and dr[a] == gen[pos + 1 + a]:
            a += 1
        if pos + 1 + a >= len(gen):
            break
        out = dr[:a] + [gen[pos + 1 + a]]
        wi = wi_of(d)
        dt = tv[wi] * (cold if not seen_w[wi] else 1.0)
        seen_w[wi] = True
        ms += dt
        pol.after_pass(d, a, out, dt)
        hist.extend(out[:-1])
        passes += 1
        drafted += d
        accepted += a
        committed += len(out)
        pos += len(out)
        produced += len(out)
    tok_total = committed + plain
    return dict(passes=passes, plain=plain, spec=passes - plain,
                drafted=drafted, accepted=accepted, tok=tok_total, ms=ms,
                tps=1000.0 * tok_total / ms if ms else 0.0)


def make(name):
    if name.startswith("k") and name[1:].isdigit():
        return Forced(int(name[1:]))
    v = dict(auto={}, nobackoff=dict(backoff=False),
             wide=dict(probe_narrow=False),
             nobackoff_wide=dict(backoff=False, probe_narrow=False),
             tol1=dict(tolerate=1.0), tol2=dict(tolerate=2.0),
             tol2_wide=dict(tolerate=2.0, probe_narrow=False),
             full=dict(full=True), full_wide=dict(full=True, probe_narrow=False),
             full_nb=dict(full=True, backoff=False),
             full_wide_nb=dict(full=True, probe_narrow=False, backoff=False))[name]
    return Auto(5, name, **v)


def main():
    dump = sys.argv[1]
    cost = [float(x) for x in sys.argv[2:6]]
    pols = sys.argv[6:] or ["k3", "k5", "auto"]
    lines = open(dump).read().split("\n")
    n_prompt = int(lines[0].split()[1])
    ids = [int(x) for x in lines[1:] if x.strip()]
    prompt, gen = ids[:n_prompt], ids[n_prompt:]
    n_gen = int(__import__("os").environ.get("N", "128"))
    base = 1000.0 / cost[0]
    for p in pols:
        pol = make(p)
        r = run(pol, prompt, gen, n_gen, cost,
                float(__import__("os").environ.get("COLD", "1.0")))
        why = ""
        if isinstance(pol, Auto):
            why = " (nodraft %d gate %d hold %d stops %d)" % (
                pol.n_nodraft, pol.n_gate, pol.n_hold, pol.n_stops)
        print("%-14s %3d passes %3d plain %3d spec drafted %3d accepted %3d"
              " tok %3d  %7.1f ms %6.2f tok/s  x%.2f" %
              (p, r["passes"], r["plain"], r["spec"], r["drafted"],
               r["accepted"], r["tok"], r["ms"], r["tps"], r["tps"] / base)
              + why)


if __name__ == "__main__":
    main()

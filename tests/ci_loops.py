#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""How many of forty greedy replies loop: ci_loops.py SERVER MODEL NAME OUT VAR=VALUE...

One greedy reply says little about a set of weights: the prompt that loops
changes with every change to them. Twenty questions in Chinese and twenty in
English, asked of one charsiu_serve; none is in chat_quality.txt. A reply loops
when it ends in one piece repeated three times or more over at least 24
characters, or when under half of its 8-grams are distinct.
"""
import json, os, re, subprocess, sys, time, urllib.request

ZH = """什么是 NPU？|写一个反转字符串的 Python 函数。|为什么天空是蓝色的？|怎么煮米饭？|用三句话介绍长城。|如何改善睡眠？
光合作用是什么？|给我讲一个短故事。|电动车和汽油车有什么区别？|怎样学好英语？|解释一下什么是通货膨胀。|推荐三本适合初学者的编程书。
月亮为什么会有圆缺？|写一封请假邮件。|咖啡和茶哪个更健康？|怎样备份电脑里的照片？|什么是操作系统？|介绍一下熊猫。
如何做番茄炒蛋？|地震发生时应该怎么办？"""
EN = """What is an NPU?|Write a C function that counts the words in a string.|Why do leaves change colour in autumn?|How do I boil an egg?
Tell me about the Roman Empire in three sentences.|How can I sleep better?|What is photosynthesis?|Tell me a short story about a fox.
What is the difference between a virus and a bacterium?|How do I learn to play the guitar?|Explain inflation to a child.
Suggest three books about space.|Why does the moon have phases?|Write a short email asking for a day off.|Is coffee good for you?
How do I back up my photos?|What does an operating system do?|Describe an octopus.|How do I make a tomato soup?|What should I do in an earthquake?"""


def loops(s):
    t = re.sub(r"\s+", "", s)
    for p in range(1, len(t) // 3 + 1):
        n = 1
        while t[-p:] == t[len(t) - (n + 1) * p:len(t) - n * p]:
            n += 1
        if n >= 3 and n * p >= 24:
            return True
    g = [t[i:i + 8] for i in range(len(t) - 7)]
    return len(g) >= 40 and len(set(g)) / len(g) < 0.5


def main():
    server, model, name, out = sys.argv[1:5]
    env = dict(os.environ, **dict(a.split("=", 1) for a in sys.argv[5:]))
    port = 18080
    log = open(f"{out}/{name}.err", "w")
    p = subprocess.Popen([server, model, "--host", "127.0.0.1", "--port", str(port), "-c", "512"],
                         env=env, stdout=log, stderr=log)
    bad, short, t0, f = [], 0, time.time(), open(f"{out}/{name}.replies", "w")
    try:
        qs = [("zh", q) for q in re.split(r"[|\n]", ZH)] + [("en", q) for q in re.split(r"[|\n]", EN)]
        assert len(qs) == 40
        for i, (lang, q) in enumerate(qs):
            body = json.dumps({"messages": [{"role": "user", "content": q}],
                               "temperature": 0, "max_tokens": 110}).encode()
            for tries in range(600):
                if p.poll() is not None:
                    sys.exit(f"FAIL {name}: the server ended, rc {p.returncode}")
                try:
                    r = urllib.request.urlopen(urllib.request.Request(
                        f"http://127.0.0.1:{port}/v1/chat/completions", body,
                        {"Content-Type": "application/json"}), timeout=1200)
                    break
                except ConnectionRefusedError:
                    time.sleep(1)
                except urllib.error.URLError as e:
                    if not isinstance(e.reason, ConnectionRefusedError):
                        raise
                    time.sleep(1)
            else:
                sys.exit(f"FAIL {name}: no server")
            m = json.load(r)["choices"][0]["message"]
            s = (m.get("reasoning_content") or "") + (m.get("content") or "")
            hit = loops(s)
            short += len(s.strip()) < 2
            if hit:
                bad.append((lang, q))
            f.write(f"--- {'LOOP ' if hit else ''}{lang} {q}\n{s}\n")
            f.flush()
    finally:
        p.terminate()
        p.wait()
    print(f"LOOPS {name}: zh {sum(l == 'zh' for l, _ in bad)}/20 en {sum(l == 'en' for l, _ in bad)}/20 "
          f"empty {short} ({time.time() - t0:.0f} s) {' | '.join(q for _, q in bad)}", flush=True)


# the detector itself, before anything is counted with it
assert loops("ok " + "NPU是NVIDIA的GPU，而GPU是硬件。" * 4)
assert loops("a" * 60) and not loops("北京是中国的首都，也是政治和文化中心。它有三千多年的历史。")
assert not loops("def f(s):\n    return s[::-1]\n\nprint(f('hello'))  # olleh, the reversed string")
if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# docs/step-table-study.md: make the texts. ARGS: DIR with pg2009 pg944 pg2055 cal-b cal-c cal-d .txt and wiki.test.raw, this tree, OUT
import re,random,sys,hashlib
C=sys.argv[1]; R=sys.argv[2]; O=sys.argv[3]
rd=lambda p:open(p,encoding='utf-8').read()
def book(n,k,seed):
    t=rd(f'{C}/pg{n}.txt'); t=t[t.index('*** START'):t.index('*** END')]
    ps=[re.sub(r'\s+',' ',p).strip() for p in t.split('\n\n')]
    ps=[p for p in ps if len(p)>300]
    r=random.Random(seed); out=[]
    for i in r.sample(range(len(ps)//10,len(ps)-12),k):
        s=''; j=i
        while len(s)<1700: s+=ps[j]+'\n\n'; j+=1
        out.append(s.strip())
    return out
def wiki(k,seed):
    t=rd(f'{C}/wiki.test.raw')[400000:]
    ps=[l.strip() for l in t.split('\n') if len(l)>500 and not l.strip().startswith('=')]
    def cl(s):
        s=re.sub(r' @([-,.])@ ',r'\1',s); s=re.sub(r' ([,.;:!?)\]])',r'\1',s); s=re.sub(r'([(\[]) ',r'\1',s)
        s=re.sub(r'" ([^"]*) "',r'"\1"',s); return s.replace(" 's","'s").replace(' <unk>','').replace('<unk>','')
    r=random.Random(seed); out=[]
    for i in r.sample(range(len(ps)-6),k):
        s=''; j=i
        while len(s)<1700: s+=cl(ps[j])+'\n\n'; j+=1
        out.append(s.strip())
    return out
ev=book(2009,3,11)+book(944,3,12)+book(2055,2,13)+wiki(8,14)
man=rd(f'{R}/tests/corpus/eval-manual.txt'); code=rd(f'{R}/tests/corpus/eval-code.txt'); l2=rd(f'{R}/tests/corpus/long2.txt')
ev+=[man[i:i+1800] for i in (0,1800,3600,5400)]+[code[:2400],code[2400:4800]]
ev+=[l2[:1490],l2[1490:]]
open(f'{O}/eval.txt','w').write('\f'.join(ev))
# other calibration sentences of calib.txt's own length (562 bytes), whole sentences, from texts written for calibration
for n,f in ((2,'cal-b'),(3,'cal-c'),(4,'cal-d')):
    t=rd(f'{C}/{f}.txt'); c=t[:600 if n!=3 else 700]; c=c[:max(m.start() for m in re.finditer(r'\.\s',c))+1]
    open(f'{O}/v{n}.txt','w').write(c); print(n,len(c.encode()),repr(c[:80]))
open(f'{O}/v1.txt','w').write(rd(f'{R}/tests/corpus/calib.txt'))
# and one of twelve pieces for a recipe that reads more text
al=[]
for f in ('cal-b','cal-c','cal-d'):
    t=rd(f'{C}/{f}.txt'); al+=[t[k:k+560] for k in (700,1700,2700,3700)]
open(f'{O}/v12.txt','w').write('\f'.join(al))
print(len(ev),[len(x) for x in ev]); print(ev[0][:200]); print(ev[9][:300]); print(ev[21][:100])

#!/usr/bin/env python3
# docs/step-table-study.md: compare the arms, position by position. ARG: a directory of charsiu_ppl --pos-out files named MODEL.ARM
import glob,sys,re,math,statistics as st,os
D=sys.argv[1]; 
def load(f): return [tuple(map(float,l.split())) for l in open(f)]
P={}
for f in glob.glob(D+'/*'):
    b=os.path.basename(f); m=re.match(r'(.*)\.(none|gguf|(?:m|dbl|[a-z0-9]+)\.v\d+)$',b)
    if m: P.setdefault(m[1],{})[m[2]]=load(f)
mean=lambda x:sum(x)/len(x)
def docse(d,docs):
    g={}
    for x,k in zip(d,docs): g.setdefault(k,[]).append(x)
    v=[mean(x) for x in g.values()]; return st.stdev(v)/math.sqrt(len(v))
T={2:4.303,3:3.182,4:2.776,5:2.571,6:2.447,7:2.365,8:2.306,1:12.7}
H={'SmolLM2-1.7B-Instruct-Q4_0','gemma-3-1b-it-Q4_0'}; vote=[];votek=[];C={}
for m,a in sorted(P.items()):
    if 'gguf' not in a: continue
    docs=[r[0] for r in a['gguf']]
    L={k:mean([r[2] for r in v]) for k,v in a.items()}; K={k:mean([r[3] for r in v]) for k,v in a.items()}
    print(f"\n{m}  gguf ppl {math.exp(L['gguf']):.2f}  "+'  '.join(f"{k} {math.exp(L[k]):.2f}/{K[k]:.3f}" for k in sorted(a) if k!='gguf'))
    ds=[];ks=[]
    for v in sorted({k.split('.')[1] for k in a if k.startswith('dbl.')}):
        if 'm.'+v not in a: continue
        d=[y[2]-x[2] for x,y in zip(a['m.'+v],a['dbl.'+v])]; k=[y[3]-x[3] for x,y in zip(a['m.'+v],a['dbl.'+v])]
        ds.append(mean(d)); ks.append(mean(k)); print(f"   {v}: dbl-m nll {mean(d):+.4f} (se over docs {docse(d,docs):.4f})  kl {mean(k):+.4f}  "+' '.join(f"{n}:{mean([x for x,q in zip(d,docs) if q in r]):+.3f}" for n,r in (('book',range(8)),('wiki',range(8,16)),('other',range(16,24)))))
    for r in ('m','dbl'):
        x=[L[k] for k in a if k.startswith(r+'.v') ]; y=[K[k] for k in a if k.startswith(r+'.v')]
        if len(x)>1: print(f"   floor {r}: sd over texts nll {st.stdev(x):.4f} kl {st.stdev(y):.4f}")
    for c in ('avg4','nf4','nm4'):
        if c+'.v0' not in a: continue
        d=[y[2]-x[2] for x,y in zip(a['m.v1'],a[c+'.v0'])]; k=[y[3]-x[3] for x,y in zip(a['m.v1'],a[c+'.v0'])]
        o=mean([L[q] for q in a if q.startswith('m.v')])
        C.setdefault(c+' nll',[]).append(mean(d)); C.setdefault(c+' kl',[]).append(mean(k))
        print(f"   {c} - m.v1: nll {mean(d):+.4f} (se over docs {docse(d,docs):.4f}) kl {mean(k):+.4f}  "+' '.join(f"{n}:{mean([x for x,q in zip(d,docs) if q in r]):+.3f}" for n,r in (('book',range(8)),('wiki',range(8,16)),('other',range(16,24))))+f"  against the mean of the m tables {L[c+'.v0']-o:+.4f}")
    if ds and m not in H: vote.append(mean(ds)); votek.append(mean(ks))
for n,v in [('dbl nll',vote),('dbl kl',votek)]+sorted(C.items()):
    if len(v)>1:
        h=T[len(v)-1]*st.stdev(v)/math.sqrt(len(v)); print(f"\nVOTE {n}: n={len(v)} mean {mean(v):+.4f} 95% [{mean(v)-h:+.4f}, {mean(v)+h:+.4f}]  "+' '.join(f'{x:+.4f}' for x in v))

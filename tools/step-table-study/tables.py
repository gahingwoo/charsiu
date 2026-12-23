#!/usr/bin/env python3
# how far apart step tables are. ARGS: DIR MODEL..., files DIR/MODEL.ARM.aclip
import struct,array,sys,glob,os,itertools
def rd(p):
    b=open(p,'rb').read(); o=12+struct.unpack('<I',b[8:12])[0]; r={}
    while o<len(b):
        n=b[o:o+80].split(b'\0')[0].decode(); N,k,g=struct.unpack('<3Q',b[o+80:o+104]); c=N*((k+g-1)//g); a=array.array('f'); a.frombytes(b[o+104:o+104+4*c]); r[n]=a; o+=104+4*c
    return r
for m in sys.argv[2:]:
    T={os.path.basename(p)[len(m)+1:-6]:rd(p) for p in glob.glob(f'{sys.argv[1]}/{m}.*.aclip')}
    for a,b in itertools.combinations(sorted(T),2):
        s=n=d=0
        for k in T[a]:
            for x,y in zip(T[a][k],T[b][k]):
                n+=1; d+=x!=y; s+=abs(abs(y)/abs(x)-1) if x else 0
        print(m[:16],a,b,f'steps differ {d/n:.3f} mean |ratio-1| {s/n:.4f}')

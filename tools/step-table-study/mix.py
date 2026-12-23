# mix.py OUT TOKENS:FILE.sq ... : token weighted mean of statistics files
import struct,array,sys
def rd(p):
    o=[]; f=open(p,'rb')
    while True:
        n=f.read(80)
        if len(n)<80: break
        k=struct.unpack('<Q',f.read(8))[0]; a=array.array('d'); a.frombytes(f.read(16*k)); o.append((n,k,a))
    return o
W=[(float(x.split(':',1)[0]),rd(x.split(':',1)[1])) for x in sys.argv[2:]]; T=sum(w for w,_ in W)
D=[(w,{(n,k):a for n,k,a in r}) for w,r in W]
with open(sys.argv[1],'wb') as f:
    for n,k,_ in W[0][1]:
        s=[0.0]*(2*k)
        for w,d in D:
            a=d[(n,k)]; s=[p+w*q for p,q in zip(s,a)]
        f.write(n+struct.pack('<Q',k)); array.array('d',[p/T for p in s]).tofile(f)

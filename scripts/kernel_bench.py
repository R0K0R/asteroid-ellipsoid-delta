import time, json, glob, os, numpy as np, cupy as cp
from ellinv.run import load
from ellinv.fit import scan_periods_batch, best_of_scan, uniqueness
from ellinv import cuda
def show(tag, sc, dt):
    b=best_of_scan(sc); u=uniqueness(sc)
    print(f"  {tag}: {dt:.1f}s  P={b.period_h:.6f} pole=({b.lam:.1f},{b.beta:.1f}) chi2={b.chi2:.1f} uniq={u['ratio']:.3f}", flush=True)
if __name__=="__main__":
    l1000,_=load(1000,'data/cache',verbose=False); l5000,_=load(5000,'data/cache',verbose=False)
    cuda.scan_many([l5000],4.4,4.5)                       # warm-up / compile
    for n,l in ((1000,l1000),(5000,l5000)):
        print(n, len(l.t), 'points')
        t=time.time(); sc=scan_periods_batch(l,2,100,device='gpu',periods_per_chunk=1024,two_stage=True); cp.cuda.Device().synchronize(); show('cupy  two-stage', sc, time.time()-t)
        t=time.time(); sc=cuda.scan_many([l],2,100)[0]; cp.cuda.Device().synchronize(); show('fused two-stage', sc, time.time()-t)
    # several asteroids in one batch: cached pilot asteroids
    nums=[int(os.path.basename(p)[:-5]) for p in sorted(glob.glob('runs/pilot300/[0-9]*.json'))][:8]
    lcs=[]
    for n in nums:
        try: lcs.append(load(n,'data/cache',verbose=False,gaia=True)[0])
        except Exception as e: print('skip',n,e)
    t=time.time(); scs=cuda.scan_many(lcs,2,100); cp.cuda.Device().synchronize(); dt=time.time()-t
    print(f"batch of {len(lcs)} asteroids ({sum(len(l.t) for l in lcs)} points): {dt:.1f}s = {dt/len(lcs):.1f}s each")
    for n,sc in zip(nums,scs):
        rec=json.load(open(f'runs/pilot300/{n}.json'))
        b=best_of_scan(sc)
        print(f"  {n}: fused P={b.period_h:.6f} vs pilot {rec['ell']['period_h']:.6f}  pole ({b.lam:.0f},{b.beta:.0f}) vs ({rec['ell']['lam']:.0f},{rec['ell']['beta']:.0f})")

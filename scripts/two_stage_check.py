import time, numpy as np
from ellinv.run import load
from ellinv.fit import scan_periods_batch, best_of_scan, uniqueness
if __name__=="__main__":
    for n in (1000, 5000):
        lcs,_=load(n,'data/cache',verbose=False)
        full=np.load(f'runs/{n}/scan.npz')
        fb=full['period_h'][full['chi2'].argmin()]
        for kf in (0.03, 0.01):
            t=time.time(); sc=scan_periods_batch(lcs,2,100,device='gpu',periods_per_chunk=1024,two_stage=True,keep_frac=kf); dt=time.time()-t
            b=best_of_scan(sc); u=uniqueness(sc)
            print(f"{n} keep {kf}: {dt/60:.1f} min, best P {b.period_h:.6f} (full {fb:.6f}), pole ({b.lam:.1f},{b.beta:.1f}), chi2 {b.chi2:.1f} (full {full['chi2'].min():.1f}), uniq ratio {u['ratio']:.3f}",flush=True)

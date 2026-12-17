import time, numpy as np
from ellinv.synth import synthetic_survey
from ellinv.fit import scan_periods_batch, best_of_scan
from ellinv.run import load
truth=dict(lam=120.,beta=45.,period_h=7.3456,phi0=30.,a_over_b=1.5,b_over_c=1.2,A0=0.5,D=0.1,k=-0.5)
if __name__=="__main__":
    lcs=synthetic_survey(truth,n_points=300,sigma_mag=0.03,seed=3)
    for dev,ch in [("cpu",32),("gpu",64),("gpu",256),("gpu",1024)]:
        t=time.time(); sc=scan_periods_batch(lcs,7.30,7.40,device=dev,periods_per_chunk=ch); dt=time.time()-t
        b=best_of_scan(sc); n=len(sc['period_h'])
        print(f"synthetic {dev} chunk={ch}: {dt:.1f}s for {n} periods ({1e3*dt/n:.1f} ms/period) bestP={b.period_h:.6f} chi2={b.chi2:.2f} pole=({b.lam:.1f},{b.beta:.1f})",flush=True)
    lcs,_=load(1000,'data/cache',verbose=False)
    for ch in (256,1024):
        t=time.time(); sc=scan_periods_batch(lcs,9.40,9.55,device="gpu",periods_per_chunk=ch); dt=time.time()-t
        b=best_of_scan(sc); n=len(sc['period_h'])
        print(f"1000 gpu chunk={ch}: {dt:.1f}s for {n} periods ({1e3*dt/n:.1f} ms/period) bestP={b.period_h:.6f} pole=({b.lam:.1f},{b.beta:.1f}) a/b={b.a_over_b:.2f} chi2red={b.chi2_red:.3f}",flush=True)

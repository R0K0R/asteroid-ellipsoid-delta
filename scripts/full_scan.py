import sys, time, numpy as np
from ellinv.synth import synthetic_survey
from ellinv.fit import scan_periods_batch
truth=dict(lam=120.,beta=45.,period_h=7.3456,phi0=30.,a_over_b=1.5,b_over_c=1.2,A0=0.5,D=0.1,k=-0.5)

if __name__ == "__main__":
    lcs=synthetic_survey(truth,n_points=300,sigma_mag=0.03,seed=3)
    t=time.time()
    out=scan_periods_batch(lcs,2.0,100.0,workers=int(sys.argv[1]))
    out['elapsed_s']=time.time()-t
    np.savez(sys.argv[2],**out)
    print('done',len(out['period_h']),'periods',out['elapsed_s'],'s',flush=True)

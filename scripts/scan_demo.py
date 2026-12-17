import sys, time, numpy as np
from ellinv.synth import synthetic_survey
from ellinv.fit import scan_periods_batch, batch_result
from ellinv.geometry import pole_vector
truth=dict(lam=120.,beta=45.,period_h=7.3456,phi0=30.,a_over_b=1.5,b_over_c=1.2,A0=0.5,D=0.1,k=-0.5)
lcs=synthetic_survey(truth,n_points=300,sigma_mag=0.03,seed=3)
lo,hi=float(sys.argv[1]),float(sys.argv[2])
t=time.time(); out=scan_periods_batch(lcs,lo,hi,workers=int(sys.argv[3]) if len(sys.argv)>3 else 1); dt=time.time()-t
n=len(out['period_h']); j=out['chi2'].argmin()
r=batch_result(out['x'][j],out['chi2'][j],out['npts'])
print(f'{n} periods {dt:.1f}s ({dt/n:.3f} s/period)')
print(r); print('pole err',np.degrees(np.arccos(pole_vector(r.lam,r.beta)@pole_vector(120,45))))
c=out['chi2']; order=np.argsort(c)
for k in order[:5]: print(' P',out['period_h'][k],'chi2',c[k])
print('median chi2',np.median(c))
np.savez(sys.argv[4] if len(sys.argv)>4 else '/dev/null', **out)

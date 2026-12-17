import json,glob,numpy as np,sys
from ellinv.dataset import labels
d=sys.argv[1]
R=[json.load(open(p)) for p in glob.glob(d+'/[0-9]*.json')]
R=[r for r in R if r['status']=='ok']
for r in R: r['labels']=labels(r['conv'],r['ell'])
S=[r for r in R if r['labels']['P_class']=='same']
db=np.array([r['labels']['dbeta'] for r in S]); be=np.array([r['ell']['beta'] for r in S]); bc=be+db
print(len(S),'same-P; |dbeta| percentiles 50/75/90/95:',np.percentile(abs(db),[50,75,90,95]).round(1))
flip=(np.sign(be)!=np.sign(bc))&(abs(be)>20)&(abs(bc)>20)
print('sign flips (both |beta|>20):',flip.sum(), ' dbeta RMS excluding flips %.1f'%np.sqrt(np.mean(db[~flip]**2)))
print('corr beta_ell vs beta_conv %.2f'%np.corrcoef(be,bc)[0,1])
print('mean |beta_ell| %.1f  mean |beta_conv| %.1f'%(abs(be).mean(),abs(bc).mean()))
for i in np.argsort(-abs(db))[:8]:
    r=S[i]; f=r['features']; print(r['number'],'beta ell %.0f conv %.0f'%(be[i],bc[i]),'npts',f['n_points'],'uniq %.2f'%f['uniq_ratio'],'a/b %.2f'%f['a_over_b'],'conv poles',r['conv']['poles'])

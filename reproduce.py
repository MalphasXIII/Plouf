import csv, numpy as np
with open('timings.csv') as f:
 R=[dict(lot=t,on=[a],texte=int(p),graine=g,n=int(n),ms=float(m),cycles=int(c)) for t,a,p,g,n,m,c in list(csv.reader(f))[1:]]
print('Trial, arms, prompts, pairs, changes (%) [speed, tokens/cycle, ms/cycle], speed CI, winning prompts')
for lots,x,y in [('eq1','S','A'),('eq1','M','S'),('eq1','M','A'),('eq2','M','A'),('eq5','M8','A'),('eq3 eq4 eq5','M8','A')]:
 def read(v):return {(r['lot'],r['texte'],r['graine']):r for r in R if r['lot'] in lots.split() and r['on']==[v]}
 a,b=read(x),read(y);assert a.keys()==b.keys()
 T=sorted(set(k[1] for k in a));d=np.array([[np.log(f(a[k])/f(b[k])) for f in (lambda r:r['n']/r['ms'],lambda r:r['n']/r['cycles'],lambda r:r['ms']/r['cycles'])] for k in a])
 z=np.array([d[[k[1]==t for k in a],0].mean() for t in T]);print(lots,x,y,len(T),len(d),np.round(np.expm1(d.mean(0))*100,2),np.round(100*np.expm1(np.percentile(np.random.default_rng(42).choice(z,(50000,len(z))).mean(1),[2.5,97.5])),2),sum(z>0))

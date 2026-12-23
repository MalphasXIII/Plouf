"""Replays recorded decode cycles (PLOUF_RECORD) under other choices of their
rows and children. Usage: replay.py cycles.jsonl index.json "1:8:22.6 ..." [out.json]

A recorded cycle verified every row of its tree, so what a step of its first k
rows would have retained is exact. What a policy sees of a cycle is what the
engine knows before it."""
import json,math,random,statistics as st,sys
C=[json.loads(l) for l in open(sys.argv[1])]; IX=json.load(open(sys.argv[2]))
pts=[(int(a),float(c)) for a,_,c in(x.split(":") for x in sys.argv[3].split())]
def cost(k):
    for (a,x),(b,y) in zip(pts,pts[1:]):
        if a<=k<=b: return x+(y-x)*(k-a)/(b-a)
    return pts[-1][1]
MS=[0]+[cost(k) for k in range(1,17)]
def walk(c):
    """Retained tokens under the first k rows of the tree, k from 1 to 16; the path's tree rows."""
    t=c["tree"]; path=[0]; r=c["retained"]
    for tok in r[:c["accepted"]]:
        n=[i for i in range(len(t)) if t[i]["parent"]==path[-1] and t[i]["token"]==tok]
        if not n: break
        path.append(n[0])
    return [1+sum(1 for x in path[1:] if x<k) for k in range(1,17)],path
G=[]
for m in IX:
    L=[]
    for c in C[m["debut"]:m["fin"]]:
        if c["forced"] or c["masked"] or len(c["tree"])<2: continue
        c["y"],c["path"]=walk(c); c["ent"]=c["rows"][min(len(c["rows"])-1,0)]["entropy"]; L.append(c)
    G.append((m["texte"],m["pense"],L))
N=sum(len(L) for *_,L in G)
def speed(ks,sel=None):
    tok=ms=0
    for g,(name,pense,L) in enumerate(G):
        if sel and not sel(name,pense): continue
        for c,k in zip(L,ks[g]): k=min(k,16); tok+=c["y"][k-1]; ms+=MS[k]
    return 1000*tok/ms if ms else 0
def best(curve):
    """k of the best rate, the shorter on a tie, for chances best first."""
    e=1.0; b=(1/MS[1],1)
    for k in range(2,min(len(curve)+1,16)+1):
        e+=min(max(curve[k-2],0),1); r=e/MS[k]
        if r>b[0]: b=(r,k)
    return b[1]
def ests(c): return sorted((x["estimate"] for x in c["tree"][1:]),reverse=True)
def logit(p): p=min(max(p,1e-4),1-1e-4); return math.log(p/(1-p))
def sig(x): return 1/(1+math.exp(-max(-30,min(30,x))))
P={}
P["Choix actuel"]=[[c["chosen"] for c in L] for *_,L in G]
for k in(8,12,16): P[f"Toujours {k}"]=[[k]*len(L) for *_,L in G]
P["Arbre d'avant"]=None
def smooth(a):
    R=[]
    for *_,L in G:
        cur=None; r=[]
        for c in L:
            r.append(best(cur) if cur else c["chosen"])
            e=ests(c); e+=[0]*(15-len(e)); cur=e if cur is None else [a*x+(1-a)*y for x,y in zip(e,cur)]
        R.append(r)
    return R
P["Arbre d'avant"]=smooth(1.0)
for a in(.7,.5,.3,.2,.1): P[f"3. Lissage {a}"]=smooth(a)
def adaptive(use_entropy,use_form,a=.5,rate=.05,mem=.85):
    """The smoothed chances scaled in logit by what recent cycles retained past
    their estimates (form) and by the target's certainty at the cycle's anchor
    (entropy of the row that chose it), both learned as cycles go."""
    R=[]; w=[0.0,0.0,0.0]
    for *_,L in G:
        cur=None; r=[]; form=0.0; ent=None
        for c in L:
            f=[1.0,form if use_form else 0.0,(ent-0.6) if use_entropy and ent is not None else 0.0]
            shift=sum(x*y for x,y in zip(w,f))
            if cur is None: r.append(c["chosen"])
            else: r.append(best([sig(logit(p)+shift) for p in cur]))
            # learn from the past cycle only: each depth's first acceptance
            if cur is not None:
                got=c["y"][15]-1; expct=[sig(logit(p)+shift) for p in cur]; miss=got-sum(expct)
                for i in range(3): w[i]+=rate*max(-2,min(2,miss/4))*f[i]; w[i]=max(-2,min(2,w[i]))
            got=c["y"][15]-1; e=ests(c); form=mem*form+(1-mem)*max(-3,min(3,got-sum(e)))
            e+=[0]*(15-len(e)); cur=e if cur is None else [a*x+(1-a)*y for x,y in zip(e,cur)]
            ent=c["rows"][pathrow(c)]["entropy"]
        R.append(r)
    return R
def pathrow(c):
    s=[r["source"] for r in c["rows"]]; last=c["path"][-1]
    return s.index(last) if last in s else 0
P["3 + 1. Forme"]=adaptive(False,True); P["3 + 2. Hésitation"]=adaptive(True,False); P["1 + 2 + 3"]=adaptive(True,True)
P["Plafond : arbre su"]=[[best(ests(c)) for c in L] for *_,L in G]
# the perfect k by a rate that pays off: argmax tokens - rate*ms at the found rate
lam=speed(P["Choix actuel"])/1000
for _ in range(20):
    ks=[[max(range(1,17),key=lambda k:c["y"][k-1]-lam*MS[k]) for c in L] for *_,L in G]; lam=speed(ks)/1000
P["Plafond : parfait"]=ks
base=P["Choix actuel"]; OUT=dict(cycles=N,politiques=[],arret={},enfants={})
prose=lambda n,p:n in("prose_fr","prose_en","conte","mail","debat","story","recette")
print("cycles",N)
def gain(ks):
    d=[]
    for g in range(len(G)):
        s=lambda q:sum(c["y"][min(k,16)-1] for c,k in zip(G[g][2],q[g]))/sum(MS[min(k,16)] for k in q[g])
        if G[g][2]: d.append((s(ks)/s(base)-1)*100)
    return st.mean(d),1.96*st.stdev(d)/len(d)**.5
for n,ks in P.items():
    m,e=gain(ks); x=dict(nom=n,tok_s=round(speed(ks),1),gain=round(m,2),marge=round(e,2),prose=round((speed(ks,prose)/speed(base,prose)-1)*100,2),reste=round((speed(ks,lambda a,b:not prose(a,b))/speed(base,lambda a,b:not prose(a,b))-1)*100,2),places=round(sum(map(sum,ks))/N,1)); OUT["politiques"].append(x); print(x)
# where the walk stopped
from collections import Counter
for nom,sel in(("prose",prose),("reste",lambda a,b:not prose(a,b))):
    K=Counter()
    for name,pense,L in G:
        if not sel(name,pense): continue
        for i,c in enumerate(L):
            d=c["accepted"]; v=c["chosen"]; y=c["y"]
            if y[min(v,16)-1]<y[15]: K["dans l'arbre, pas vérifié"]+=1; continue
            if d>=7: K["7 devinés ou plus"]+=1; continue
            t=c["retained"][d] if d<len(c["retained"]) else None
            K["parmi les 16, pas dans l'arbre" if t in c["candidates"][16*d:16*d+16] else "absent des 16 candidats"]+=1
    n=sum(K.values()); OUT["arret"][nom]={k:round(100*v/n,1) for k,v in K.most_common()}; print(nom,OUT["arret"][nom])
# strategy 4: the chance one of m children of a visited row is what the target takes
random.seed(1)
def target(row,top_p=.95):
    s=0; T={}
    for i,p in zip(row["ids"],row["p"]):
        T[i]=p; s+=p
        if s>=top_p: break
    z=sum(T.values()); return {i:p/z for i,p in T.items()}
def reject(T,q,order):
    """Recursive rejection over children in the order drawn: the chance none is kept."""
    p=dict(T); q=dict(q); left=1.0
    for x in order:
        zq=sum(q.values())
        if zq<=0: break
        qx=q[x]/zq; keep=min(1.0,p.get(x,0)/qx) if qx>0 else 0; left*=1-keep
        if left<=1e-9: return 0.0
        r={i:max(v-q.get(i,0)/zq,0) for i,v in p.items()}; z=sum(r.values()); p={i:v/z for i,v in r.items()} if z>0 else {}
        q.pop(x)
    return left
def draw(q,m):
    q=dict(q); o=[]
    for _ in range(min(m,len(q))):
        z=sum(q.values()); u=random.random()*z
        for i,v in q.items():
            u-=v
            if u<=0: break
        o.append(i); q.pop(i)
    return o
A={}
for name,pense,L in G:
    for c in L:
        s=[r["source"] for r in c["rows"]]
        for d,n in enumerate(c["path"][:7]):
            if n not in s or d>=7: continue
            q={i:p for i,p in zip(c["candidates"][16*d:16*d+16],c["tree"][n]["next"]) if p>0}
            if len(q)<4 or sum(q.values())<=0: continue
            T=target(c["rows"][s.index(n)]); top=sorted(q,key=q.get,reverse=True); hard=q[top[0]]/sum(q.values())<.5
            for m in(1,2,3,4):
                w=st.mean(1-reject(T,q,draw(q,m)) for _ in range(3)); t=sum(T.get(x,0) for x in top[:m])
                # m-1 likeliest by membership, then one drawn against what they leave
                h=sum(T.get(x,0) for x in top[:m-1]); T2={i:p for i,p in T.items() if i not in top[:m-1]}; z=sum(T2.values()); q2={i:p for i,p in q.items() if i not in top[:m-1]}
                if z>0: zq=sum(q2.values()); h+=z*sum(min(p/z,q2.get(i,0)/zq) for i,p in T2.items())
                for cle in("tout","difficile" if hard else "facile"): A.setdefault((cle,m),[]).append((w,t,h))
for (cle,m),v in sorted(A.items()):
    r=[round(100*st.mean(x[i] for x in v),1) for i in range(3)]; OUT["enfants"][f"{cle} {m}"]=dict(tirage=r[0],meilleurs=r[1],melange=r[2],n=len(v)); print(cle,m,"tirage",r[0],"meilleurs",r[1],"melange",r[2],"n",len(v))
if len(sys.argv)>4: json.dump(OUT,open(sys.argv[4],"w"),ensure_ascii=False,indent=1)

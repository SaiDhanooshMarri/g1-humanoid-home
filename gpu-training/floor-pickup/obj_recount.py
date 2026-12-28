"""Independent recount of the final test from the raw rows (strict rule, Wilson intervals, exact paired test, failure causes).
Run inside runs/objects_final.
"""
import json, collections, numpy as np
from math import comb, sqrt
def L(n):
    R=[json.loads(l) for l in open(f"ev/test_{n}.jsonl")]; D={}
    for r in R:
        if "error" in r: print("ERR",n,r["seed"]); continue
        assert r["seed"] not in D or D[r["seed"]]["success"]==r["success"]; D[r["seed"]]=r
    assert sorted(D)==list(range(93000,93400)),n; return D,len(R)
S=lambda r: all([r["placed"],r["upright"],r["released"],r["standing"],r["completed"],not r["fell"],r["dist_to_coaster"]<.05,r["others_ok"],r["others_mm"]<50])
def W(k,n):
    z=1.96;p=k/n;c=(p+z*z/2/n)/(1+z*z/n);h=z*sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n);return f"{100*(c-h):.1f}-{100*(c+h):.1f}"
def why(r):
    if r["fell"]: return "fell"
    if not r.get("lifted",True): return "not lifted"
    if not r["placed"]: return "lifted, not on the sideboard at the end"
    if not r["upright"]: return "not upright"
    if not r["released"]: return "not released"
    if not r["others_ok"]: return "other object moved/knocked"
    if r["dist_to_coaster"]>=.05: return "off the mat"
    if not r["completed"]: return "time over"
    return "other"
T={n:L(n) for n in "teacher ppo3800 tryold0 shared0 shared1 single0 single2 mugppo0".split()}
for n,(D,m) in T.items():
    ok={s:S(r) for s,r in D.items()}; k=sum(ok.values()); diff=[s for s in D if ok[s]!=D[s]["success"]]
    K={q:sum(ok[s] for s in D if D[s]["kind"]==q) for q in ("mug","bottle","box","can")}
    print(n,"lines",m,"strict",k,W(k,400),{q:(v,W(v,100)) for q,v in K.items()},"mismatch",diff[:5],len(diff))
P,Q=T["ppo3800"][0],T["teacher"][0]
for q in (None,"mug","bottle","box","can"):
    a=sum(S(P[s]) and not S(Q[s]) for s in P if q in(None,P[s]["kind"]));b=sum(S(Q[s]) and not S(P[s]) for s in P if q in(None,P[s]["kind"]))
    print("paired",q,a,b,"p=%.2g"%min(1,2*sum(comb(a+b,i) for i in range(min(a,b)+1))/2**(a+b)))
for n in ("ppo3800","teacher","tryold0"):
    D=T[n][0]; print(n,collections.Counter((why(r)) for r in D.values() if not S(r)), collections.Counter(why(r) for r in D.values() if not S(r) and r["kind"]=="box"))
for s,r in P.items():
    if not S(r): print(s,r["kind"],r["mat"],why(r),"t",r["sim_time"],"mm",round(1000*r["dist_to_coaster"]),"oth",r["others_mm"],"lift",r["lifted"],"phi",r["phi"],"teacher",S(Q[s]))
for n in T:
    D=T[n][0]; g=[r["jerk"] for r in D.values() if S(r)]; print(n,"jerk of successes median",np.median(g),"p90",round(np.percentile(g,90),1),"time",np.median([r["sim_time"] for r in D.values() if S(r)]),"foot",np.median([r["foot_move_mm"] for r in D.values()]))

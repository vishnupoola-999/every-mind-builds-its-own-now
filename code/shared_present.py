import random, statistics as st
random.seed(42)
C=299_792_458.0
# flash at origin, t=0. Two observers at different distances, different brains.
agents={"A":{"dist_m":10.0,"neural_ms":80.0,"jit":10.0},
        "B":{"dist_m":1_000_000.0,"neural_ms":140.0,"jit":20.0}}  # B is 1000 km away, slower brain
N=10000
def own(a):
    light=a["dist_m"]/C*1000
    neural=max(20,random.gauss(a["neural_ms"],a["jit"]))
    return light, light+neural
res={"indep":[], "inst":[], "lightlink":[]}
viol_inst=0
for _ in range(N):
    la,ta=own(agents["A"]); lb,tb=own(agents["B"])
    res["indep"].append(tb-ta)
    # (2) instantaneous coupling: shared clock, joint stamp = first mind to perceive, broadcast instantly
    joint=min(ta,tb)
    res["inst"].append(0.0)
    # cross-mind effect: does the coupled agent 'perceive' before its own light even arrived / before its own brain finished?
    if joint < tb: viol_inst+=1
    # (3) physically allowed coupling: link signal travels at c between agents (distance ~ 1000 km)
    link=abs(agents["B"]["dist_m"]-agents["A"]["dist_m"])/C*1000
    sa=min(ta, tb+link); sb=min(tb, ta+link)
    res["lightlink"].append(sb-sa)
for k,v in res.items():
    print(f"{k:10s} mean diff B-A = {st.mean(v):8.3f} ms  sd = {st.pstdev(v):7.3f}  min={min(v):8.3f} max={max(v):8.3f}")
print("light delays ms: A=%.6f B=%.3f"%(agents['A']['dist_m']/C*1000, agents['B']['dist_m']/C*1000))
print(f"instant-coupled runs where B's stamp precedes B's own perception: {viol_inst}/{N} ({100*viol_inst/N:.1f}%)")
print("mean lead (ms) B 'knew' before its own signal:", st.mean([0]) )

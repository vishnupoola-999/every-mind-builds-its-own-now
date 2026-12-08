"""Re-runs shared_present.py and noise_slope.py with identical seeds/parameters,
saves charts + results.json. Run: venv/bin/python make_charts.py"""
import random, math, json, statistics as st
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG="#faf8f3"; INK="#1d1b18"; MUTE="#6b665c"; A="#2f5d8a"; B="#b4532a"; G="#3f7d58"; RED="#b3261e"
plt.rcParams.update({"font.family":"DejaVu Serif","font.size":13,"axes.facecolor":BG,"figure.facecolor":BG,
  "savefig.facecolor":BG,"axes.edgecolor":MUTE,"axes.labelcolor":INK,"xtick.color":MUTE,"ytick.color":MUTE,
  "text.color":INK,"axes.spines.top":False,"axes.spines.right":False})
OUT="site/img/"
def save(fig,name): fig.savefig(OUT+name,dpi=170,bbox_inches="tight"); plt.close(fig)

# ---------- Part 1: shared_present.py (identical logic/seed) ----------
random.seed(42); C=299_792_458.0
ag={"A":{"d":10.0,"n":80.0,"j":10.0},"B":{"d":1_000_000.0,"n":140.0,"j":20.0}}
N=10000
def own(a):
    light=a["d"]/C*1000; neural=max(20,random.gauss(a["n"],a["j"])); return light, light+neural
indep=[];light_link=[];viol=0;lead=[]
link=abs(ag["B"]["d"]-ag["A"]["d"])/C*1000
for _ in range(N):
    la,ta=own(ag["A"]); lb,tb=own(ag["B"])
    indep.append(tb-ta)
    joint=min(ta,tb)
    if joint<tb: viol+=1; lead.append(tb-joint)
    sa=min(ta,tb+link); sb=min(tb,ta+link); light_link.append(sb-sa)
indep=np.array(indep); light_link=np.array(light_link)
R={"shared_present":{"N":N,"indep_mean":indep.mean(),"indep_sd":indep.std(),"indep_min":indep.min(),"indep_max":indep.max(),
 "inst_diff":0.0,"inst_viol":viol,"inst_viol_pct":100*viol/N,"inst_lead_mean_over_viol":float(np.mean(lead)),"inst_lead_mean_over_all":float(np.sum(lead)/N),
 "link_ms":link,"lightlink_mean":light_link.mean(),"lightlink_sd":light_link.std(),"lightlink_min":light_link.min(),"lightlink_max":light_link.max()}}

# (a)
fig,ax=plt.subplots(figsize=(9,5))
ax.hist(indep,bins=60,color=B,alpha=.85,edgecolor=BG)
m=indep.mean(); ax.axvline(0,color=INK,lw=1.2,ls=":"); ax.axvline(m,color=INK,lw=2)
ax.set_ylim(0,ax.get_ylim()[1]*1.12); ax.text(m+5,ax.get_ylim()[1]*.96,f"mean = {m:.1f} ms",fontsize=14,fontweight="bold",va="top")
ax.text(0.98,0.80,f"{N:,} runs\nspread (sd) ≈ {indep.std():.0f} ms\nrange {indep.min():.0f} to +{indep.max():.0f} ms",transform=ax.transAxes,ha="right",va="top",color=MUTE)
ax.set_xlabel("When B stamps the flash minus when A does (ms)"); ax.set_ylabel("Number of runs")
ax.set_title("Independent minds disagree about when the flash happened",loc="left",fontsize=15,fontweight="bold")
save(fig,"a_independent.png")

# (b)
fig,(a1,a2)=plt.subplots(1,2,figsize=(10,4.6),gridspec_kw={"width_ratios":[1.1,1]})
a1.bar([0],[N],width=0.6,color=G); a1.set_xlim(-5,5); a1.set_ylim(0,N*1.18); a1.set_xticks([-4,-2,0,2,4])
a1.text(0,N*1.03,f"all {N:,} runs at exactly 0.000 ms",ha="center",fontweight="bold",color=G)
a1.set_xlabel("B − A timestamp difference (ms)"); a1.set_ylabel("Number of runs"); a1.set_title("Agreement: perfect",loc="left",fontweight="bold")
pct=100*viol/N
a2.barh([0],[pct],color=RED,height=.3); a2.barh([0],[100-pct],left=pct,color="#d9d3c5",height=.3)
a2.set_xlim(0,100); a2.set_yticks([]); a2.set_xlabel("% of runs"); a2.spines["left"].set_visible(False)
a2.text(50,.25,f"{pct:.1f}% of runs: B 'knew' before\nits own light and brain signal arrived\n(on average {np.mean(lead):.1f} ms early)",ha="center",va="bottom",color=RED,fontweight="bold",fontsize=11.5)
a2.set_ylim(-.5,1.1); a2.set_title("Price: faster-than-light information",loc="left",fontweight="bold")
fig.suptitle("Instant link between minds: a shared present, but only if signals beat light",x=0.01,ha="left",fontsize=14.5,fontweight="bold",y=1.02)
fig.tight_layout(); save(fig,"b_instant_link.png")

# (c)
fig,ax=plt.subplots(figsize=(9,4.8))
ax.hist(light_link,bins=np.linspace(-3.6,3.6,73),color=A,alpha=.9,edgecolor=BG)
ax.axvline(link,color=INK,ls="--",lw=1.6); ax.axvline(0,color=MUTE,ls=":",lw=1.2); ax.set_xlim(-4.2,4.6); ax.set_ylim(0,N*1.15)
nneg=int((light_link<0).sum())
ax.text(link-.2,N*1.07,f"light travel time over 1,000 km = {link:.2f} ms",ha="right",fontweight="bold")
ax.text(0.03,0.62,bbox=dict(facecolor=BG,edgecolor="none"),s=f"mean gap = {light_link.mean():.2f} ms\n{N:,} runs: gap is +{link:.2f} ms in {N-nneg:,},\n−{link:.2f} ms in {nneg} (when B’s brain wins);\nnever 0",transform=ax.transAxes,color=MUTE)
ax.set_xlabel("B − A timestamp difference (ms)"); ax.set_ylabel("Number of runs")
ax.set_title("Link at the speed of light: the gap stays",loc="left",fontsize=15,fontweight="bold")
save(fig,"c_lightspeed_link.png")

# ---------- Part 2: noise_slope.py (identical logic/seed/order) ----------
rng=np.random.default_rng(7); Ck=299_792.458
def run(dist_km,n):
    sdA=rng.uniform(20,60,n); sdB=rng.uniform(20,60,n)
    tA=0.01/Ck*1000+np.maximum(80,rng.normal(200,sdA)); tB=dist_km/Ck*1000+np.maximum(80,rng.normal(200,sdB)); return tB-tA
noise={}
for key,label,near,far,n in [("earth","Earth scale\n1 km vs 3,000 km",1,3000,5000),("human","Room-to-room scale\n10 m vs 1 km",0.01,1,5000)]:
    gn=run(near,n); gf=run(far,n)
    x=np.r_[np.full(n,near),np.full(n,far)]; y=np.r_[gn,gf]
    co=np.polyfit(x,y,1); b=co[0]; res=y-np.polyval(co,x)
    se=np.sqrt(res.var(ddof=2)/((x-x.mean())**2).sum()); z=b/se; p=math.erfc(abs(z)/math.sqrt(2))
    noise[key]={"label":label,"n_per":n,"trials":2*n,"near_km":near,"far_km":far,"near_mean":gn.mean(),"far_mean":gf.mean(),
      "near_se":gn.std(ddof=1)/np.sqrt(n),"far_se":gf.std(ddof=1)/np.sqrt(n),"slope_per_1000km":b*1000,"true_slope_per_1000km":1000/Ck*1000,"t":z,"p":p,
      "true_gap_ms":(far-near)/Ck*1000}
R["noise"]=noise
fig,axs=plt.subplots(1,2,figsize=(10.5,5),sharey=True)
for ax,key in zip(axs,["earth","human"]):
    d=noise[key]; vals=[d["near_mean"],d["far_mean"]]; err=[1.96*d["near_se"],1.96*d["far_se"]]
    ax.bar([0,1],vals,yerr=err,color=[A,B],width=.55,capsize=7,error_kw={"lw":1.8,"ecolor":INK})
    ax.axhline(0,color=MUTE,lw=1)
    ax.plot([-.4,1.4],[0,d["true_gap_ms"]],color=INK,ls="--",lw=1.2) if False else None
    ax.scatter([1],[d["true_gap_ms"]],marker="_",s=1200,color=INK,zorder=5,linewidths=2.5,label="true light-delay gap")
    ax.set_xticks([0,1]); ax.set_xticklabels([f"near\n({d['near_km']:g} km)",f"far\n({d['far_km']:,g} km)"])
    ax.set_title(d["label"],fontsize=13,fontweight="bold")
    for i,(v,e) in enumerate(zip(vals,err)): ax.text(i,max(v,0)+e+.4,f"{v:.2f} ms",ha="center",fontweight="bold")
    verdict=f"slope {d['slope_per_1000km']:.2f} ms/1,000 km vs true {d['true_slope_per_1000km']:.2f}\np = {d['p']:.0e}: survives" if key=="earth" else f"p = {d['p']:.1f}: indistinguishable\nfrom zero (true gap ≈ {d['true_gap_ms']*1000:.1f} µs)"
    ax.text(.5,.98,verdict,transform=ax.transAxes,ha="center",va="top",color=G if key=="earth" else RED,fontweight="bold",fontsize=11.5)
axs[0].set_ylabel("Mean timestamp gap, B − A (ms)"); axs[0].legend(loc="lower right",frameon=False,fontsize=10.5)
axs[0].set_ylim(-4,20)
fig.suptitle("With human-sized noise (20–60 ms jitter): distance shows at Earth scale, not room scale",x=0.01,ha="left",fontsize=14,fontweight="bold",y=1.01)
fig.text(0.01,-0.03,"Bars: mean gap over 5,000 trials per condition. Error bars: 95% confidence interval.",color=MUTE,fontsize=10.5)
fig.tight_layout(); save(fig,"d_noise_distance.png")

# ---------- OG preview image 1200x630 ----------
fig=plt.figure(figsize=(12,6.3),dpi=100); fig.patch.set_facecolor(BG)
fig.text(.06,.74,"There is no shared “now.”",fontsize=44,fontweight="bold",va="center")
fig.text(.06,.60,"Every mind builds its own.",fontsize=44,fontweight="bold",va="center",color=B)
fig.text(.06,.40,f"{indep.mean():.0f} ms apart  ·  {pct:.1f}% need faster-than-light info  ·  {light_link.mean():.1f} ms light-speed gap",fontsize=19,color=INK,va="center")
fig.text(.06,.30,"A simulation-only exploration of subjective time",fontsize=16,color=MUTE,va="center")
fig.text(.06,.12,"Vishnu Teja Poola  ·  @VishnuTejaPoola",fontsize=17,color=MUTE,va="center")
fig.savefig(OUT+"og.png",dpi=100,facecolor=BG); plt.close(fig)

def conv(o):
    if isinstance(o,dict): return {k:conv(v) for k,v in o.items()}
    if isinstance(o,(np.floating,float)): return float(o)
    return o
json.dump(conv(R),open("results.json","w"),indent=1)
print(json.dumps(conv(R),indent=1))

import numpy as np
import math
rng=np.random.default_rng(7)
C=299_792.458  # km/s
def run(dist_km,N):
    # agent A sits next to the flash (10 m); agent B at dist_km. Same mean brain (200 ms reaction), per-trial jitter sd drawn 20-60 ms
    sdA=rng.uniform(20,60,N); sdB=rng.uniform(20,60,N)
    tA=0.01/C*1000+np.maximum(80,rng.normal(200,sdA))
    tB=dist_km/C*1000+np.maximum(80,rng.normal(200,sdB))
    return tB-tA
for label,near,far,N in [("Earth-scale (1 km vs 3000 km)",1,3000,5000),("Human-scale (10 m vs 1 km)",0.01,1,5000)]:
    g_near=run(near,N); g_far=run(far,N)
    x=np.r_[np.full(N,near),np.full(N,far)]; y=np.r_[g_near,g_far]
    b=np.polyfit(x,y,1)[0]; res=y-np.polyval(np.polyfit(x,y,1),x)
    se=np.sqrt(res.var(ddof=2)/((x-x.mean())**2).sum()); z=b/se; p=math.erfc(abs(z)/math.sqrt(2))
    print(label, f"trials={2*N}", f"near mean={g_near.mean():.3f}±{g_near.std(ddof=1)/np.sqrt(N):.3f} ms", f"far mean={g_far.mean():.3f}±{g_far.std(ddof=1)/np.sqrt(N):.3f} ms",
          f"slope={b*1000:.4f} ms per 1000 km (true {1000/C*1000:.4f})", f"t={z:.1f} p={p:.2g}", sep=" | ")

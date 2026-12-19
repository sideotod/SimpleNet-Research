import json,numpy as np
R=[json.loads(l) for l in open("hyp_check.jsonl")]
def get(cfg): return [r for r in R if r["config"]==cfg]
keys=["spearman_s_probe_y","auroc_probe_vs_normal","auroc_defect_vs_normal","frac_defect_above_normal_p99","frac_probe_above_normal_p99","auroc_defect_vs_highd_normal_s","auroc_defect_vs_highd_normal_d","auroc_defect_vs_allnormal_d","rank_s_of_highd_normals","spearman_s_defect_d"]
for res in ("224","288"):
    print("== resolution",res)
    for cfg in ("base"+res,"gd"+res):
        rs=get(cfg); print(cfg,len(rs),{k:round(float(np.mean([r[k] for r in rs])),3) for k in keys})
    b,g=get("base"+res),get("gd"+res)
    for k in ("spearman_s_probe_y","auroc_defect_vs_highd_normal_s","rank_s_of_highd_normals"):
        bi={r["class"]:r[k] for r in b}; gi={r["class"]:r[k] for r in g}
        print(k,"GD>base in",sum(gi[c]>bi[c] for c in gi),"/15")
    bb={r["class"]:r for r in b}
    print("auroc defect vs highd-normal (base,gd):",{r["class"]:(round(bb[r["class"]]["auroc_defect_vs_highd_normal_s"],3),round(r["auroc_defect_vs_highd_normal_s"],3)) for r in g})
    print("spearman s_probe,y (base,gd):",{r["class"]:(round(bb[r["class"]]["spearman_s_probe_y"],2),round(r["spearman_s_probe_y"],2)) for r in g})

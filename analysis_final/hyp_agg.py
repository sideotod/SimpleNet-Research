import json,numpy as np
R=[json.loads(l) for l in open("hyp_check.jsonl")]
def mean(f,cfg): return np.mean([f(r) for r in R if r["config"]==cfg])
for cfg in ("gd224","gd288"):
    rs=[r for r in R if r["config"]==cfg]
    print("==",cfg,len(rs))
    print("H0 y median probe/defect/normal", [round(mean(lambda r:r[k][2],cfg),2) for k in ("y_probe_q","y_defect_q","y_normal_test_q")])
    print("H0 frac defect below probe median (mean; #classes>0.5)", round(mean(lambda r:r["frac_defect_below_probe_median"],cfg),3), sum(r["frac_defect_below_probe_median"]>0.5 for r in rs))
    print("H0 frac defect below probe q25", round(mean(lambda r:r["frac_defect_below_probe_q25"],cfg),3))
    print("H3 adapter y median probe/defect", [round(mean(lambda r:r[k][2],cfg),2) for k in ("yad_probe_q","yad_defect_q")], "frac below", round(mean(lambda r:r["frac_defect_below_probe_median_ad"],cfg),3))
    for k in ("k16","k64","k90"):
        print("H1 energy",k,{g:round(mean(lambda r:r["en_"+k][g],cfg),3) for g in ("train","normal_test","defect","probe","random")}, "defect<normal in", sum(r["en_"+k]["defect"]<r["en_"+k]["normal_test"] for r in rs),"/15")
    print("H1 layer3",{g:round(mean(lambda r:r["layer3_energy"][g],cfg),3) for g in ("train","normal_test","defect","probe")}, "defect<probe in", sum(r["layer3_energy"]["defect"]<r["layer3_energy"]["probe"] for r in rs))
    print("H2 s median probe/defect/normal",[round(mean(lambda r:r[k][2],cfg),2) for k in ("s_probe_q","s_defect_q","s_normal_q")])
    for k in ("auroc_probe_vs_normal","auroc_defect_vs_normal","frac_probe_above_normal_p99","frac_defect_above_normal_p99","spearman_s_probe_y","spearman_s_probe_yad","s_probe_minus_target_median","spearman_s_defect_d"):
        print("H2",k,round(mean(lambda r:r[k],cfg),3),"min/max",round(min(r[k] for r in rs),3),round(max(r[k] for r in rs),3))
    print("defect/probe s median ratio:",{r["class"]:round(r["s_defect_q"][2]/r["s_probe_q"][2],2) for r in rs})
    print("auroc defect:",{r["class"]:round(r["auroc_defect_vs_normal"],3) for r in rs})

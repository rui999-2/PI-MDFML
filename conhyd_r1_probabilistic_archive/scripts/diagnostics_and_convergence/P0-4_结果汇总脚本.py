import csv, json, math, statistics
from pathlib import Path
import numpy as np

root=Path(r"F:\PI-MDFML_research_workstream_B\P0_followup_20261030\P0_4_volume_convergence\results\full")
def read(name):
    with (root/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))
def write(name, rows):
    with (root/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
conv=read("volume_convergence.csv")
uniform=read("independent_uniform_crosscheck_repaired.csv")
threshold=read("threshold_repeatability_repaired.csv")
repro=read("importance_reproduction_check.csv")
alphas=(0.5,0.8,0.9,0.95)
prefixes=(4096,8192,16384,32768)
cr=[]; change_rows=[]; ur=[]; tr=[]; zero_total=0
for a in alphas:
    for n in prefixes:
        cur=[r for r in conv if float(r["alpha"])==a and int(r["selected_volume_samples"])==n]
        if len(cur)!=300: raise ValueError((a,n,len(cur)))
        rel=np.array([float(r["relative_se"]) for r in cur])
        ess=np.array([float(r["ess"]) for r in cur])
        zeros=sum(r["zero_hits"].lower()=="true" for r in cur); zero_total+=zeros
        cr.append({"alpha":a,"volume_samples":n,"n":len(cur),"relse_median":np.median(rel),"relse_p95":np.quantile(rel,.95),"relse_max":rel.max(),"relse_gt5pct":int((rel>.05).sum()),"ess_min":ess.min(),"zero_hits":zeros})
    cur=[r for r in conv if float(r["alpha"])==a and int(r["selected_volume_samples"])==32768]
    delta=np.array([float(r["change_from_previous_prefix"]) for r in cur])
    frac=float((delta<=.05).mean()); avg=float(delta.mean())
    change_rows.append({"alpha":a,"n":len(cur),"fraction_change_le5pct":frac,"mean_abs_relative_change":avg,"p95_change":np.quantile(delta,.95),"max_change":delta.max(),"pass":frac>=.95 and avg<=.02})
    cur=[r for r in uniform if float(r["alpha"])==a]
    z=np.array([float(r["difference_in_combined_se"]) for r in cur])
    rel=np.array([float(r["uniform_relative_se"]) for r in cur])
    hits=[int(r["box_hit_count"]) for r in cur]
    ur.append({"alpha":a,"n":len(cur),"z_mean":z.mean(),"z_p95":np.quantile(z,.95),"z_max":z.max(),"within_3se":int((z<=3).sum()),"uniform_relse_median":np.median(rel),"uniform_relse_p95":np.quantile(rel,.95),"zero_hits":sum(x==0 for x in hits),"pass":bool(z.max()<=3 and min(hits)>0)})
    groups={}
    for r in threshold:
        if float(r["alpha"])==a:
            k=(r["method"],r["seed"],r["head"],r["sample_id"])
            groups.setdefault(k,[]).append(float(r["volume_at_32768_m4"]))
    cvs=[statistics.stdev(v)/statistics.mean(v) for v in groups.values()]
    tr.append({"alpha":a,"n":len(cvs),"threshold_volume_cv_median":np.median(cvs),"threshold_volume_cv_p95":np.quantile(cvs,.95),"threshold_volume_cv_max":max(cvs)})
write("summary_convergence_by_alpha.csv",cr)
write("summary_prefix_change.csv",change_rows)
write("summary_uniform_crosscheck.csv",ur)
write("summary_threshold_repeatability.csv",tr)
summary={"status":"completed","convergence_300_pass":all(r["pass"] for r in change_rows),"zero_importance_hits_all_prefixes":zero_total==0,"uniform_crosscheck_pass":all(r["pass"] for r in ur),"importance_reproduction_pass":len(repro)==120 and all(r["pass"].lower()=="true" for r in repro),"all_criteria_pass":all(r["pass"] for r in change_rows) and zero_total==0 and all(r["pass"] for r in ur) and len(repro)==120 and all(r["pass"].lower()=="true" for r in repro),"max_uniform_difference_in_combined_se":max(r["z_max"] for r in ur),"min_fraction_16k_to_32k_change_le5pct":min(r["fraction_change_le5pct"] for r in change_rows),"max_mean_16k_to_32k_change":max(r["mean_abs_relative_change"] for r in change_rows),"zero_hits":zero_total}
(root/"p0_4_validation_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
p=root/"progress.json"; prog=json.loads(p.read_text(encoding="utf-8")); prog.update({"status":"completed","completed_distributions":300,"expected_distributions":300,"crosscheck_repair_status":"completed"}); p.write_text(json.dumps(prog,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(summary,ensure_ascii=False,indent=2))
for name,rows in (("PREFIX_CHANGE",change_rows),("UNIFORM",ur),("THRESHOLD",tr)):
    print(name); [print(r) for r in rows]

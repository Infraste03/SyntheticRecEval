from __future__ import annotations
import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
from synthetic_rec_eval.generators.common import file_sha256
def load(p):
    with open(p,encoding="utf-8") as f:return json.load(f)
def run(r2:Path,out:Path):
    mp=r2/"r2b_manifest.json"; cp=r2/"condition_metrics.csv"; dp=r2/"structural_diagnostics.csv"; qp=r2/"query_metrics.parquet"; kp=r2/"r2b_checks.csv"
    for p in (mp,cp,dp,qp,kp):
        if not p.is_file():raise FileNotFoundError(p)
    m=load(mp); c=pd.read_csv(cp); d=pd.read_csv(dp); k=pd.read_csv(kp); rows=[]
    def add(n,z,x):rows.append({"check":n,"status":"PASS" if z else "FAIL","detail":x})
    add("manifest_pass",m.get("status")=="PASS",str(m.get("status"))); add("conditions_complete",len(c)==m.get("expected_conditions")==42,f"{len(c)}/42")
    add("checks_pass",bool((k.status=="PASS").all()),f"failures={(k.status!='PASS').sum()}"); add("sources",set(c.source)=={"real_training","G1_aggregate","G2_behavior_aware"},str(sorted(c.source.unique())))
    add("diagnostics_complete",len(d)==21,f"rows={len(d)}"); add("test_excluded",m.get("test_status")=="SEALED_NOT_ANALYZED" and m.get("test_events_passed_to_analytical_code") is False and m.get("test_queries_loaded") is False and m.get("test_metrics_computed") is False,"sealed")
    for p in (cp,dp,qp,kp):add(f"hash::{p.name}",m["outputs"].get(p.name,{}).get("sha256")==file_sha256(p),p.name)
    checks=pd.DataFrame(rows); fail=checks[checks.status!="PASS"]; out.mkdir(parents=True,exist_ok=True); checks.to_csv(out/"r2_lock_checks.csv",index=False)
    summary=c.groupby(["source","task"])[["recall_at_10","ndcg_at_10","hit_rate_at_10","map_at_10"]].agg(["mean","min","max","std"]).reset_index(); summary.columns=["_".join(x).rstrip("_") for x in summary.columns]; sp=out/"r2_metrics_by_source.csv"; summary.to_csv(sp,index=False)
    decision={"status":"PASS" if fail.empty else "FAIL","phase":"B2C_R2_FINAL_LOCK","created_utc":datetime.now(timezone.utc).isoformat(),"r2b_manifest_sha256":file_sha256(mp),"condition_metrics_sha256":file_sha256(cp),"query_metrics_sha256":file_sha256(qp),"structural_diagnostics_sha256":file_sha256(dp),"summary_sha256":file_sha256(sp),"locked_hyperparameters":m["locked_hyperparameters"],"interpretation_status":"descriptive_validation_only_no_inferential_claim","test_status":m["test_status"],"r3_bpr_validation_authorized":fail.empty,"failed_checks":fail.check.tolist()}
    (out/"r2_lock_decision.json").write_text(json.dumps(decision,indent=2),encoding="utf-8"); print(json.dumps(decision,indent=2))
    if not fail.empty:raise RuntimeError(fail.check.tolist())
def main():
    a=argparse.ArgumentParser(); a.add_argument("--r2-dir",type=Path,default=Path("results/recommenders/prime_pantry/v1/r2_official")); a.add_argument("--output-dir",type=Path,default=Path("results/recommenders/prime_pantry/v1/r2_lock")); z=a.parse_args(); run(z.r2_dir,z.output_dir)
if __name__=="__main__":main()

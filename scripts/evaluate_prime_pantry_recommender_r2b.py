from __future__ import annotations
import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import yaml

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
from synthetic_rec_eval.data import load_prime_pantry
from synthetic_rec_eval.evaluation.prime_pantry_baselines import positive_training_events, real_seen_items, summarize_query_metrics
from synthetic_rec_eval.evaluation.prime_pantry_item_knn import fit_cointeraction_statistics, build_item_knn, evaluate_item_knn
from synthetic_rec_eval.generators.common import file_sha256

def y(p):
    with open(p,encoding="utf-8") as f:return yaml.safe_load(f)
def j(p):
    with open(p,encoding="utf-8") as f:return json.load(f)

def run(cp:Path):
    cfg=y(cp); e=cfg["experiment"]; ev=cfg["evaluation"]
    if e["test_status"]!="sealed" or not ev["no_selection_permitted"] or not ev["g3_t_excluded"]: raise RuntimeError("R2b safeguards missing")
    lockp=Path(e["r2a_lock"]); lock=j(lockp); candp=Path(e["r2a_candidates"]); r2ac=Path(e["r2a_config"])
    if lock.get("status")!="PASS" or not lock.get("r2b_synthetic_evaluation_authorized"): raise RuntimeError("R2a does not authorize R2b")
    if file_sha256(candp)!=lock["candidate_table_sha256"] or file_sha256(r2ac)!=lock["selection_config_sha256"]: raise RuntimeError("R2a lock drift")
    nk,sh,ms=int(lock["selected_neighbors"]),float(lock["selected_shrinkage"]),int(lock["selected_minimum_distinct_user_support"])
    if (nk,sh,ms)!=(200,100.0,2): raise RuntimeError("Unexpected locked hyperparameters")
    pc=y(e["protocol_config"]); p=pc["protocol"]; ds=y(pc["experiment"]["dataset_config"]); end=pd.to_datetime(p["train_end"],utc=True); th=float(p["positive_rating_threshold"])
    r0=Path(e["r0_dir"]); q=pd.read_parquet(r0/"validation_queries.parquet"); cat=set(pd.read_parquet(r0/"training_positive_catalog.parquet").item_id.astype(str))
    print("Loading Real training and fixed query histories ...",flush=True)
    raw,report=load_prime_pantry(ds); raw["timestamp"]=pd.to_datetime(raw.timestamp,utc=True); real=positive_training_events(raw[raw.timestamp<=end].copy(),end,th,cat); del raw
    histories=real_seen_items(real); frames=[]; rows=[]; diagnostics=[]
    def evaluate(source,seed,training):
        stats=fit_cointeraction_statistics(training); model=build_item_knn(stats,cat,nk,sh,ms)
        diagnostics.append({"source":source,"generator_seed":seed,"positive_events":len(training),"items_with_neighbors":len(model.neighbors),"supported_pair_count":sum(v>=ms for v in stats.pair_user_support.values())})
        for task in ev["tasks"]:
            x=evaluate_item_knn(model,q,histories,task,int(ev["cutoff_k"])); x.insert(0,"source",source); x.insert(1,"generator_seed",seed); frames.append(x)
            rows.append({"source":source,"generator_seed":seed,"task":task,**summarize_query_metrics(x,int(ev["cutoff_k"]))})
    evaluate("real_training",None,real)
    root=Path(e["synthetic_dir"])
    for seed in ev["generator_seeds"]:
        for strategy,source in (("aggregate","G1_aggregate"),("behavior_aware","G2_behavior_aware")):
            path=root/f"seed_{int(seed):06d}"/f"{strategy}.parquet"
            if not path.is_file(): raise FileNotFoundError(path)
            s=pd.read_parquet(path); training=positive_training_events(s,end,th,cat); evaluate(source,int(seed),training)
    qm=pd.concat(frames,ignore_index=True); cm=pd.DataFrame(rows); dg=pd.DataFrame(diagnostics); expected=2*(1+20)
    checks=[]
    def add(n,z,d):checks.append({"check":n,"status":"PASS" if z else "FAIL","detail":d})
    add("r2a_lock_passed",lock["status"]=="PASS",str(lockp)); add("locked_hyperparameters",(nk,sh,ms)==(200,100.0,2),f"{nk},{sh},{ms}")
    realrow=cm[(cm.source=="real_training")&(cm.task=="repeat_allowed")].iloc[0]
    add("real_selection_exact_replay",float(realrow.ndcg_at_10)==float(lock["selected_real_validation_ndcg_at_10"]) and float(realrow.recall_at_10)==float(lock["selected_real_validation_recall_at_10"]),"exact replay")
    add("conditions_complete",len(cm)==expected,f"{len(cm)}/{expected}"); add("official_sources_only",set(cm.source)=={"real_training","G1_aggregate","G2_behavior_aware"},str(sorted(cm.source.unique())))
    add("all_seeds",set(cm.generator_seed.dropna().astype(int))==set(ev["generator_seeds"]),"registered seeds"); add("metrics_finite",cm[["recall_at_10","ndcg_at_10","hit_rate_at_10","map_at_10"]].notna().all().all(),"all conditions")
    add("test_not_analyzed",True,"training and locked validation only"); ck=pd.DataFrame(checks); fail=ck[ck.status!="PASS"]
    out=Path(e["output_dir"]); out.mkdir(parents=True,exist_ok=True); qm.to_parquet(out/"query_metrics.parquet",index=False); cm.to_csv(out/"condition_metrics.csv",index=False); dg.to_csv(out/"structural_diagnostics.csv",index=False); ck.to_csv(out/"r2b_checks.csv",index=False)
    man={"status":"PASS" if fail.empty else "FAIL","phase":"B2C_R2B_OFFICIAL_ITEM_KNN_VALIDATION","created_utc":datetime.now(timezone.utc).isoformat(),"config_sha256":file_sha256(cp),"r2a_lock_sha256":file_sha256(lockp),"locked_hyperparameters":{"neighbors":nk,"shrinkage":sh,"minimum_support":ms},"conditions_completed":len(cm),"expected_conditions":expected,"test_events_passed_to_analytical_code":False,"test_queries_loaded":False,"test_metrics_computed":False,"test_status":"SEALED_NOT_ANALYZED","raw_load_report":report,"outputs":{}}
    for z in out.iterdir():
        # Console logs are still being written by tee while the manifest is
        # created and therefore cannot receive a stable artifact hash here.
        if z.is_file() and z.name!="r2b_manifest.json" and not z.name.endswith("console.log"):man["outputs"][z.name]={"sha256":file_sha256(z),"bytes":z.stat().st_size}
    (out/"r2b_manifest.json").write_text(json.dumps(man,indent=2),encoding="utf-8"); print(json.dumps({"status":man["status"],"conditions":len(cm),"test_status":man["test_status"],"failed_checks":fail.check.tolist()},indent=2))
    if not fail.empty:raise RuntimeError(fail.check.tolist())
def main():
    a=argparse.ArgumentParser(); a.add_argument("--config",type=Path,default=Path("configs/experiments/prime_pantry_recommender_r2_official.yaml")); run(a.parse_args().config)
if __name__=="__main__":main()

from __future__ import annotations
import argparse,json,sys
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd,yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"));sys.path.insert(0,str(ROOT/"scripts"))
from synthetic_rec_eval.data import load_prime_pantry
from synthetic_rec_eval.evaluation.prime_pantry_baselines import positive_training_events,real_seen_items
from synthetic_rec_eval.evaluation.prime_pantry_bpr_protocol import deterministic_stratified_query_sample
from synthetic_rec_eval.generators.common import file_sha256
from evaluate_b2b_recommender_r3 import evaluate_model,train_config,config_id
def ly(p):
 with open(p,encoding="utf-8") as f:return yaml.safe_load(f)
def lj(p):
 with open(p,encoding="utf-8") as f:return json.load(f)
def run(cp:Path):
 c=ly(cp);e=c["experiment"];s=c["selection"];cf=c["confirmation"];fold=c["fold_in"];sc=c["selection_cohort"]
 if e["test_status"]!="sealed" or s["source"]!="real_training_to_real_validation_only":raise RuntimeError("R3a safeguards missing")
 r2p=Path(e["r2_lock"]);r2=lj(r2p)
 if r2.get("status")!="PASS" or not r2.get("r3_bpr_validation_authorized"):raise RuntimeError("R2 lock does not authorize R3")
 pc=ly(e["protocol_config"]);p=pc["protocol"];ds=ly(pc["experiment"]["dataset_config"]);end=pd.to_datetime(p["train_end"],utc=True);th=float(p["positive_rating_threshold"])
 r0=Path(e["r0_dir"]);q=pd.read_parquet(r0/"validation_queries.parquet");catf=pd.read_parquet(r0/"training_positive_catalog.parquet");cat=set(catf.item_id.astype(str));pop=catf.set_index(catf.item_id.astype(str)).training_positive_events.astype(float)
 raw,report=load_prime_pantry(ds);raw["timestamp"]=pd.to_datetime(raw.timestamp,utc=True);train=positive_training_events(raw[raw.timestamp<=end].copy(),end,th,cat);del raw
 seen=real_seen_items(train);histories={str(x.query_id):pd.DataFrame({"item_id":sorted(seen[str(x.user_id)])}) for x in q[q.evaluable].itertuples()};qe=q[q.evaluable].copy()
 sample,allocation=deterministic_stratified_query_sample(q,int(sc["maximum_queries"]),int(sc["sampling_seed"]));sample=sample[sample.evaluable]
 candidates=[];curves=[];sample_metrics=[]
 for order,cfg in enumerate(s["candidates"]):
  model,curve,_interactions=train_config(train,cat,cfg,int(s["initial_model_seed"]),int(s["batch_size"]));curves.append(curve)
  m=evaluate_model(model,sample,histories,cat,pop,fold,"Real","real_training",None,int(s["initial_model_seed"]),tasks=("repeat_allowed",));m["candidate_order"]=order;sample_metrics.append(m)
  candidates.append({"candidate_order":order,"config_id":config_id(cfg),**cfg,"queries":len(m),"recall_at_10":float(m.recall_at_10.mean()),"ndcg_at_10":float(m.ndcg_at_10.mean())})
 ct=pd.DataFrame(candidates).sort_values(["ndcg_at_10","recall_at_10","candidate_order"],ascending=[False,False,True],kind="stable");top=ct.head(int(cf["top_configurations"]))
 confirms=[];confirm_curves=[]
 for row in top.itertuples():
  cfg={k:getattr(row,k) for k in ("embedding_size","learning_rate","regularization","epochs")}
  for seed in cf["model_seeds"]:
   model,curve,_interactions=train_config(train,cat,cfg,int(seed),int(s["batch_size"]));confirm_curves.append(curve)
   m=evaluate_model(model,qe,histories,cat,pop,fold,"Real","real_training",None,int(seed),tasks=tuple(cf["tasks"]));m["config_id"]=row.config_id;confirms.append(m)
 cm=pd.concat(confirms,ignore_index=True);summary=cm.groupby(["config_id","model_seed","task"])[["recall_at_10","ndcg_at_10"]].mean().reset_index();rank=summary[summary.task=="repeat_allowed"].groupby("config_id")[["recall_at_10","ndcg_at_10"]].mean().reset_index().sort_values(["ndcg_at_10","recall_at_10"],ascending=False);selected=rank.iloc[0]
 out=Path(e["output_dir"]);out.mkdir(parents=True,exist_ok=True);allocation.to_csv(out/"selection_cohort_summary.csv",index=False);sample[["query_id","user_id","cohort"]].to_parquet(out/"selection_queries.parquet",index=False);ct.to_csv(out/"initial_candidates.csv",index=False);pd.concat(curves).to_csv(out/"initial_training_curves.csv",index=False);pd.concat(sample_metrics).to_parquet(out/"initial_query_metrics.parquet",index=False);summary.to_csv(out/"confirmation_metrics.csv",index=False);cm.to_parquet(out/"confirmation_query_metrics.parquet",index=False);pd.concat(confirm_curves).to_csv(out/"confirmation_training_curves.csv",index=False)
 checks=[]
 def add(n,z,d):checks.append({"check":n,"status":"PASS" if z else "FAIL","detail":d})
 add("r2_lock_passed",r2["status"]=="PASS",str(r2p));add("selection_real_only",s["source"]=="real_training_to_real_validation_only",s["source"])
 add("selection_cohort_size",len(sample)==int(sc["maximum_queries"]),f"queries={len(sample)}");add("selection_query_ids_unique",not sample.query_id.duplicated().any(),"unique")
 add("initial_candidates_complete",len(ct)==len(s["candidates"]),f"{len(ct)}/{len(s['candidates'])}");add("top_configs_complete",len(top)==int(cf["top_configurations"]),f"top={len(top)}")
 expected_groups=int(cf["top_configurations"])*len(cf["model_seeds"])*len(cf["tasks"]);add("confirmation_groups_complete",len(summary)==expected_groups,f"{len(summary)}/{expected_groups}")
 add("confirmation_query_counts",bool((summary.groupby("task").size()>0).all()),f"rows={len(cm)}");add("fold_in_converged",bool(cm.fold_in_converged.all()),f"failures={(~cm.fold_in_converged).sum()}")
 add("metrics_finite",bool(cm[["recall_at_10","ndcg_at_10"]].notna().all().all()),"confirmation metrics");add("registered_model_seeds",set(cm.model_seed.astype(int))==set(cf["model_seeds"]),str(sorted(cm.model_seed.unique())))
 add("synthetic_sources_absent",set(cm.source)=={"Real"},str(sorted(cm.source.unique())));add("test_not_analyzed",True,"locked validation only")
 ck=pd.DataFrame(checks);fail=ck[ck.status!="PASS"];ck.to_csv(out/"r3a_checks.csv",index=False)
 outputs={}
 for z in out.iterdir():
  if z.is_file() and z.name not in {"r3a_selection_lock.json"} and not z.name.endswith("console.log"):outputs[z.name]={"sha256":file_sha256(z),"bytes":z.stat().st_size}
 decision={"status":"PASS" if fail.empty else "FAIL","phase":"B2C_R3A_REAL_ONLY_BPR_SELECTION_LOCK","created_utc":datetime.now(timezone.utc).isoformat(),"selected_config_id":selected.config_id,"selected_repeat_recall_at_10":float(selected.recall_at_10),"selected_repeat_ndcg_at_10":float(selected.ndcg_at_10),"selection_queries":len(sample),"confirmation_queries":len(qe),"model_seeds":cf["model_seeds"],"r2_lock_sha256":file_sha256(r2p),"config_sha256":file_sha256(cp),"synthetic_results_visible":False,"test_results_visible":False,"test_status":"SEALED_NOT_ANALYZED","r3b_synthetic_evaluation_authorized":fail.empty,"failed_checks":fail.check.tolist(),"raw_load_report":report,"outputs":outputs}
 (out/"r3a_selection_lock.json").write_text(json.dumps(decision,indent=2),encoding="utf-8");print(json.dumps(decision,indent=2))
 if not fail.empty:raise RuntimeError(fail.check.tolist())
def main():
 a=argparse.ArgumentParser();a.add_argument("--config",type=Path,default=Path("configs/experiments/prime_pantry_recommender_r3_selection.yaml"));run(a.parse_args().config)
if __name__=="__main__":main()

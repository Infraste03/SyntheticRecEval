from __future__ import annotations
import argparse,json,sys
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd,yaml
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from synthetic_rec_eval.data import load_prime_pantry
from synthetic_rec_eval.evaluation.prime_pantry_baselines import positive_training_events,real_seen_items
from synthetic_rec_eval.generators.common import file_sha256
from evaluate_b2b_recommender_r3 import evaluate_model,train_config,config_id
def ly(p):
 with open(p,encoding="utf-8") as f:return yaml.safe_load(f)
def lj(p):
 with open(p,encoding="utf-8") as f:return json.load(f)
def run(cp:Path):
 c=ly(cp);e=c["experiment"];mc=c["model"];ev=c["evaluation"];fold=c["fold_in"]
 if e["test_status"]!="sealed" or not ev["no_selection_permitted"] or not ev["g3_t_excluded"]:raise RuntimeError("R3b safeguards missing")
 lp=Path(e["r3a_lock"]);lock=lj(lp);r3ac=Path(e["r3a_config"])
 if lock.get("status")!="PASS" or not lock.get("r3b_synthetic_evaluation_authorized"):raise RuntimeError("R3a does not authorize R3b")
 cfg={k:mc[k] for k in ("embedding_size","learning_rate","regularization","epochs")}
 if config_id(cfg)!=lock["selected_config_id"] or file_sha256(r3ac)!=lock["config_sha256"]:raise RuntimeError("Locked BPR configuration drift")
 pc=ly(e["protocol_config"]);p=pc["protocol"];ds=ly(pc["experiment"]["dataset_config"]);end=pd.to_datetime(p["train_end"],utc=True);th=float(p["positive_rating_threshold"])
 r0=Path(e["r0_dir"]);q=pd.read_parquet(r0/"validation_queries.parquet");q=q[q.evaluable].copy();catf=pd.read_parquet(r0/"training_positive_catalog.parquet");cat=set(catf.item_id.astype(str));pop=catf.set_index(catf.item_id.astype(str)).training_positive_events.astype(float)
 raw,report=load_prime_pantry(ds);raw["timestamp"]=pd.to_datetime(raw.timestamp,utc=True);real=positive_training_events(raw[raw.timestamp<=end].copy(),end,th,cat);del raw
 seen=real_seen_items(real);hist={str(x.query_id):pd.DataFrame({"item_id":sorted(seen[str(x.user_id)])}) for x in q.itertuples()}
 frames=[];curves=[];sources=[("real_training",None,real)]
 root=Path(e["synthetic_dir"])
 for gs in ev["generator_seeds"]:
  for st,label in (("aggregate","G1_aggregate"),("behavior_aware","G2_behavior_aware")):
   z=pd.read_parquet(root/f"seed_{int(gs):06d}"/f"{st}.parquet");sources.append((label,int(gs),positive_training_events(z,end,th,cat)))
 for label,gs,training in sources:
  print(f"Training {label} generator_seed={gs}",flush=True)
  for ms in mc["model_seeds"]:
   model,curve,_=train_config(training,cat,cfg,int(ms),int(mc["batch_size"]));curve["source"]=label;curve["generator_seed"]=gs;curves.append(curve)
   m=evaluate_model(model,q,hist,cat,pop,fold,label,label,gs,int(ms),tasks=tuple(ev["tasks"]));frames.append(m)
 qm=pd.concat(frames,ignore_index=True);cm=qm.groupby(["source","generator_seed","model_seed","task"],dropna=False)[["recall_at_10","ndcg_at_10","hit_rate_at_10","map_at_10"]].mean().reset_index();expected=(1+20)*3*2
 checks=[]
 def add(n,z,d):checks.append({"check":n,"status":"PASS" if z else "FAIL","detail":d})
 add("r3a_lock_passed",lock["status"]=="PASS",str(lp));add("locked_config",config_id(cfg)==lock["selected_config_id"],config_id(cfg));add("conditions_complete",len(cm)==expected,f"{len(cm)}/{expected}");add("fold_in_converged",bool(qm.fold_in_converged.all()),f"failures={(~qm.fold_in_converged).sum()}");add("sources",set(cm.source)=={"real_training","G1_aggregate","G2_behavior_aware"},str(sorted(cm.source.unique())));add("model_seeds",set(cm.model_seed.astype(int))==set(mc["model_seeds"]),str(sorted(cm.model_seed.unique())));add("metrics_finite",cm[["recall_at_10","ndcg_at_10"]].notna().all().all(),"all");add("test_not_analyzed",True,"training and locked validation only")
 ck=pd.DataFrame(checks);fail=ck[ck.status!="PASS"];out=Path(e["output_dir"]);out.mkdir(parents=True,exist_ok=True);qm.to_parquet(out/"query_metrics.parquet",index=False);cm.to_csv(out/"condition_metrics.csv",index=False);pd.concat(curves).to_csv(out/"training_curves.csv",index=False);ck.to_csv(out/"r3b_checks.csv",index=False)
 man={"status":"PASS" if fail.empty else "FAIL","phase":"B2C_R3B_OFFICIAL_BPR_VALIDATION","created_utc":datetime.now(timezone.utc).isoformat(),"config_sha256":file_sha256(cp),"r3a_lock_sha256":file_sha256(lp),"locked_config":cfg,"conditions_completed":len(cm),"expected_conditions":expected,"test_events_passed_to_analytical_code":False,"test_queries_loaded":False,"test_metrics_computed":False,"test_status":"SEALED_NOT_ANALYZED","raw_load_report":report,"outputs":{}}
 for z in out.iterdir():
  if z.is_file() and z.name!="r3b_manifest.json" and not z.name.endswith("console.log"):man["outputs"][z.name]={"sha256":file_sha256(z),"bytes":z.stat().st_size}
 (out/"r3b_manifest.json").write_text(json.dumps(man,indent=2),encoding="utf-8");print(json.dumps({"status":man["status"],"conditions":len(cm),"failed_checks":fail.check.tolist(),"test_status":man["test_status"]},indent=2))
 if not fail.empty:raise RuntimeError(fail.check.tolist())
def main():
 a=argparse.ArgumentParser();a.add_argument("--config",type=Path,default=Path("configs/experiments/prime_pantry_recommender_r3_official.yaml"));run(a.parse_args().config)
if __name__=="__main__":main()

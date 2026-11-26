from __future__ import annotations
import hashlib
import numpy as np
import pandas as pd

def deterministic_stratified_query_sample(
    queries: pd.DataFrame, maximum: int, seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required={"query_id","user_id","cohort","evaluable"}
    missing=required-set(queries.columns)
    if missing: raise ValueError(f"Query sample missing columns: {sorted(missing)}")
    eligible=queries[queries.evaluable].copy()
    if eligible.query_id.duplicated().any(): raise ValueError("query_id must be unique")
    if maximum<=0: raise ValueError("maximum must be positive")
    if len(eligible)<=maximum:
        selected=eligible.copy()
    else:
        counts=eligible.cohort.value_counts().sort_index()
        raw=counts/counts.sum()*maximum
        allocation=np.floor(raw).astype(int).clip(lower=1)
        while allocation.sum()<maximum:
            remainder=(raw-allocation).sort_values(ascending=False,kind="stable")
            allocation.loc[remainder.index[0]]+=1
        while allocation.sum()>maximum:
            candidates=allocation[allocation>1].sort_values(ascending=False,kind="stable")
            allocation.loc[candidates.index[0]]-=1
        parts=[]
        for cohort,n in allocation.items():
            part=eligible[eligible.cohort==cohort].copy()
            part["_key"]=part.query_id.astype(str).map(lambda q: hashlib.sha256(f"{seed}|{q}".encode()).hexdigest())
            parts.append(part.sort_values("_key",kind="stable").head(int(n)).drop(columns="_key"))
        selected=pd.concat(parts,ignore_index=True)
    selected=selected.sort_values("query_id",kind="stable").reset_index(drop=True)
    summary=eligible.groupby("cohort").size().rename("eligible_queries").to_frame()
    chosen=selected.groupby("cohort").size().rename("selected_queries")
    summary=summary.join(chosen,how="left").fillna(0).reset_index()
    summary["selected_queries"]=summary.selected_queries.astype(int)
    return selected,summary

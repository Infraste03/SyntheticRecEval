import pandas as pd
from synthetic_rec_eval.evaluation.prime_pantry_bpr_protocol import deterministic_stratified_query_sample

def test_selection_sample_is_deterministic_stratified_and_target_blind():
    rows=[]
    for i in range(200):
        rows.append({"query_id":f"q{i}","user_id":f"u{i}","cohort":"low" if i<150 else "high","evaluable":True,"target_items":"secret-a"})
    frame=pd.DataFrame(rows); first,summary=deterministic_stratified_query_sample(frame,100,91)
    changed=frame.copy(); changed["target_items"]="secret-b"
    second,_=deterministic_stratified_query_sample(changed,100,91)
    assert first.query_id.tolist()==second.query_id.tolist()
    assert len(first)==100 and set(first.cohort)=={"low","high"}
    assert summary.selected_queries.sum()==100

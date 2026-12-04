import pandas as pd
import pytest
from adaptation.seed_replay import build_development_samples, select_balanced
from adaptation.replay_buffer import ReplayBuffer
from features.feature_extractor import FEATURE_COLUMNS

def _inputs(tmp_path):
    rows=[]
    for i in range(8):
        r={c: float(i+j) for j,c in enumerate(FEATURE_COLUMNS)}; r["label"] = 1 if i < 4 else 0; rows.append(r)
    f,s=tmp_path/"features.csv",tmp_path/"splits.csv"
    pd.DataFrame(rows).to_csv(f,index=False)
    pd.DataFrame({"row_index":range(8),"validation_split":["development"]*8}).to_csv(s,index=False)
    return f,s

def test_development_source_and_label_conversion(tmp_path):
    f,s=_inputs(tmp_path); samples,counts=build_development_samples(f,s)
    assert len(samples)==8 and counts=={"0":4,"1":4}
    assert {x["label_source"] for x in samples}=={"dataset_ground_truth"}
    assert {x["verification_method"] for x in samples}=={"original_dataset_label"}

def test_non_development_rows_are_not_selected(tmp_path):
    f,s=_inputs(tmp_path); splits=pd.read_csv(s); splits.loc[0,"validation_split"]="untouched_test"; splits.to_csv(s,index=False)
    samples,_=build_development_samples(f,s)
    assert len(samples)==7 and all(x["validation_split"]=="development" for x in samples)

def test_replay_rejects_eval_partition():
    b=ReplayBuffer(capacity=5)
    with pytest.raises(ValueError,match="evaluation|test|leakage"):
        b.add_sample({"features":[0.0]*len(FEATURE_COLUMNS),"feature_columns":FEATURE_COLUMNS,"label":0,"verified":True,"is_pseudo_label":False,"label_source":"dataset_ground_truth","validation_split":"untouched_test","split":"development"})

def test_verified_only_requires_both_classes():
    b=ReplayBuffer(capacity=10)
    for c in (0,1):
        b.add_sample({"features":[float(c)]*len(FEATURE_COLUMNS),"feature_columns":FEATURE_COLUMNS,"label":c,"verified":True,"is_pseudo_label":False,"label_source":"dataset_ground_truth","verification_method":"original_dataset_label","split":"development"})
    b.add_sample({"features":[2.0]*len(FEATURE_COLUMNS),"feature_columns":FEATURE_COLUMNS,"label":1,"verified":False,"is_pseudo_label":True,"label_source":"pseudo","confidence":.95})
    got=b.get_samples(verified_only=True,require_both_classes=True)
    assert {x["label"] for x in got}=={0,1}
    assert all(x["label_source"]=="dataset_ground_truth" for x in got)

def test_balanced_selection():
    rows=[{"label":c,"sample_id":f"{c}-{i}"} for c in (0,1) for i in range(10)]
    got=select_balanced(rows,8)
    assert len(got)==8 and sum(x["label"]==0 for x in got)==4 and sum(x["label"]==1 for x in got)==4

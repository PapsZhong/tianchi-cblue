import argparse
from cblue_project.symptom_model import train_symptoms

p=argparse.ArgumentParser()
for name in ("source","base","output"):p.add_argument("--"+name,required=True)
p.add_argument("--epochs",type=int,default=5)
p.add_argument("--batch-size",type=int,default=64)
p.add_argument("--max-length",type=int,default=192)
p.add_argument("--seed",type=int,default=42)
p.add_argument("--data-origin",default="hf_mirror_pending_official_comparison")
a=p.parse_args()
train_symptoms(a.source,a.base,a.output,a.epochs,a.batch_size,a.max_length,a.seed,a.data_origin)

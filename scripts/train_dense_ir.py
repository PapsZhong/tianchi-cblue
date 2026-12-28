import argparse
from cblue_project.dense_retrieval import fit
p=argparse.ArgumentParser()
for key in ['source','base','output']:p.add_argument('--'+key,required=True)
p.add_argument('--bm25-model',default='')
p.add_argument('--epochs-a',type=int,default=2)
p.add_argument('--epochs-b',type=int,default=1)
a=p.parse_args();fit(a.source,a.base,a.output,bm25_model=a.bm25_model or None,
                     epochs_a=a.epochs_a,epochs_b=a.epochs_b)

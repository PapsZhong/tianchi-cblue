import argparse
from cblue_project.causal_linker import fit
p=argparse.ArgumentParser()
for key in ['source','base','output']:p.add_argument('--'+key,required=True)
p.add_argument('--epochs',type=int,default=10)
p.add_argument('--max-length',type=int,default=384)
p.add_argument('--batch-size',type=int,default=8)
a=p.parse_args();fit(a.source,a.base,a.output,a.epochs,a.max_length,a.batch_size)

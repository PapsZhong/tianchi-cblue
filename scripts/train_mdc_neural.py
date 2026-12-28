import argparse
from cblue_project.mdc_neural import fit
p=argparse.ArgumentParser()
for key in ['source','base','output']:p.add_argument('--'+key,required=True)
p.add_argument('--epochs',type=int,default=4)
p.add_argument('--batch-size',type=int,default=32)
p.add_argument('--seed',type=int,default=42)
a=p.parse_args();fit(a.source,a.base,a.output,epochs=a.epochs,batch_size=a.batch_size,seed=a.seed)

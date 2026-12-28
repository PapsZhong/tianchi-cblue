import argparse
from cblue_project.cdee_tagger import fit
p=argparse.ArgumentParser()
for key in ['source','base','output']:p.add_argument('--'+key,required=True)
p.add_argument('--epochs',type=int,default=6)
p.add_argument('--batch-size',type=int,default=8)
p.add_argument('--memory-fraction',type=float,default=.4)
a=p.parse_args();fit(a.source,a.base,a.output,epochs=a.epochs,batch_size=a.batch_size,memory_fraction=a.memory_fraction)

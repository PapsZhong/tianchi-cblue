import argparse
from cblue_project.full_submission import package_full
p=argparse.ArgumentParser()
for key in ['data','predictions','baseline','output','reports']:p.add_argument('--'+key,required=True)
a=p.parse_args()
r=package_full(a.data,a.predictions,a.baseline,a.output,a.reports)
print({k:v for k,v in r.items() if k!='checks'})

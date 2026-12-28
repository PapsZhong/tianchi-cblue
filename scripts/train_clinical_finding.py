import argparse
from cblue_project.clinical_finding import train_finding
from cblue_project.data import write_json

p=argparse.ArgumentParser()
for name in ("source","output","prediction","report"):p.add_argument("--"+name,required=True)
a=p.parse_args();result=train_finding(a.source,a.output,a.prediction);write_json(a.report,result)
print({"dev_metrics":result["dev_metrics"],"status":"reload_verified_exported"},flush=True)

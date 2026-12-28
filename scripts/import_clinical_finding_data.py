import argparse
from cblue_project.clinical_finding import import_finding_data
from cblue_project.data import write_json

p=argparse.ArgumentParser()
for name in ("archive","output","report"):p.add_argument("--"+name,required=True)
a=p.parse_args();result=import_finding_data(a.archive,a.output);write_json(a.report,result)
print(result)

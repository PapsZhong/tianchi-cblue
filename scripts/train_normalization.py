import argparse
from cblue_project.normalization import fit_normalization
p=argparse.ArgumentParser()
p.add_argument("--source",required=True);p.add_argument("--output",required=True)
a=p.parse_args();print(fit_normalization(a.source,a.output),flush=True)

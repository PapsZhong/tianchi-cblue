import argparse
from cblue_project.report_retrieval import fit_report_retrieval

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",required=True);p.add_argument("--output",required=True)
    a=p.parse_args();print(fit_report_retrieval(a.source,a.output),flush=True)

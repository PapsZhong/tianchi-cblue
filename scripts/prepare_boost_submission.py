import argparse
from cblue_project.boost_submission import package_boost
p=argparse.ArgumentParser()
p.add_argument('--predictions', nargs='+', required=True)
p.add_argument('--base', default='submissions/cblue3_all19_20261030.zip')
p.add_argument('--output', default='submissions/cblue3_boost_20261102.zip')
p.add_argument('--reports', default='artifacts/reports/boost_20261102')
a=p.parse_args()
replacements={}
for item in a.predictions:
    path=__import__('pathlib').Path(item)
    replacements[{
        'MedDG_test.json':'meddg','KUAKE-IR_test.tsv':'ir','CMeIE-V2_test.jsonl':'cmeie',
        'CHIP-MDCFNPC_test.jsonl':'mdc','IMCS-V2-MRG_test.json':'mrg','KUAKE-QTR_test.json':'qtr',
        'CHIP-CTC_test.json':'ctc','KUAKE-QIC_test.json':'qic','KUAKE-QQR_test.json':'qqr',
        'CHIP-STS_test.json':'sts','CMedCausal_test.json':'causal','CHIP-CDEE_test.json':'cdee','CHIP-CDN_test.json':'cdn'}.get(path.name)] = path
if None in replacements:
    raise ValueError('Unknown prediction file name: '+str(a.predictions))
report=package_boost(a.base, replacements, a.output, __import__('pathlib').Path(a.reports),
                     data='data/alltasks_20261030')
print(report['archive_sha256'], report['archive_bytes'], 'bytes;', report['replaced_count'], 'files replaced')

"""Fetch the official checker sources from one immutable Git revision."""
import argparse
from pathlib import Path
import urllib.request
from cblue_project.data import sha256,write_json

REVISION="6a2c54f6a69265a33181c752a5350277149b8883"
FILES=("format_checker.py","format_checker_CMeEE.py","format_checker_CDN.py",
       "format_checker_IMCS_V2_NER.py","format_checker_IMCS_V2_DAC.py",
       "format_checker_IMCS_V2_SR.py","format_checker_IMCS_V2_MRG.py")
p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
for name in FILES:
    url=f"https://raw.githubusercontent.com/CBLUEbenchmark/CBLUE/{REVISION}/format_checker/{name}"
    with urllib.request.urlopen(url,timeout=60) as response:data=response.read()
    path=a.output/name
    if path.exists() and path.read_bytes()!=data:raise ValueError("Existing checker differs from locked revision")
    path.write_bytes(data)
write_json(a.output/"source_manifest.json",{"repository":"https://github.com/CBLUEbenchmark/CBLUE",
           "revision":REVISION,"files":{name:sha256(a.output/name) for name in FILES}})
print("Verified official checker sources:",len(FILES))

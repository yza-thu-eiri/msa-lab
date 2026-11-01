#!/usr/bin/env python3
"""Positive and targeted negative fixture runner for W10 lint.py."""
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT=pathlib.Path(__file__).resolve().parent.parent
GOOD=ROOT/"fixtures/good"
CASES=json.loads((ROOT/"fixtures/cases.json").read_text(encoding="utf-8"))

def run(root):
    proc=subprocess.run([sys.executable,str(ROOT/"lint.py"),"--root",str(root),"--json"],capture_output=True,text=True)
    return proc.returncode,json.loads(proc.stdout),proc.stderr

if __name__=="__main__":
    results=[]
    rc,obj,err=run(GOOD)
    results.append(("positive_good",rc==0 and obj["status"]=="PASS" and obj["pages"]==2 and obj["claims"]==2,rc,obj["errors"]))
    for case in CASES:
        with tempfile.TemporaryDirectory() as tmp:
            dest=pathlib.Path(tmp)
            shutil.copytree(GOOD,dest,dirs_exist_ok=True)
            file=dest/case["file"]
            if case["operation"]=="delete":
                file.unlink()
            else:
                raw=file.read_text(encoding="utf-8")
                if case["from"] not in raw:raise RuntimeError("bad fixture: "+case["name"])
                file.write_text(raw.replace(case["from"],case["to"],1),encoding="utf-8")
            rc,obj,err=run(dest)
            codes={e["code"] for e in obj["errors"]}
            results.append((case["name"],rc==1 and case["expect"] in codes,rc,sorted(codes)))
    for name,ok,rc,codes in results:
        print(f"{'PASS' if ok else 'FAIL'} {name} exit={rc} codes={codes}")
    print(f"SUMMARY {sum(x[1] for x in results)}/{len(results)}")
    sys.exit(0 if all(x[1] for x in results) else 1)

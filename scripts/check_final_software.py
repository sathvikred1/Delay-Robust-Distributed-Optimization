"""Run the actual software suite and retain its result as paper evidence."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",default="results/final_study")
    args=parser.parse_args()
    output=Path(args.results).resolve()
    manifest=json.loads((output/"experiment_config.json").read_text())
    if not manifest["complete"]:
        raise ValueError("Do not run tests alongside timed measurements")
    env=dict(os.environ,MPLCONFIGDIR=str(ROOT/".mplconfig"))
    process=subprocess.run([sys.executable,"-m","pytest","-q"],cwd=ROOT,env=env,text=True,
                           stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (output/"software_test_output.txt").write_text(process.stdout)
    matched=re.search(r"(\d+) passed",process.stdout)
    report=dict(passed=process.returncode==0 and matched is not None,
                passed_tests=int(matched[1]) if matched else 0,exit_code=process.returncode,
                command="python -m pytest -q",output="software_test_output.txt")
    (output/"software_verification.json").write_text(json.dumps(report,indent=2)+"\n")
    print(process.stdout,end="")
    if not report["passed"]:
        raise SystemExit(process.returncode or 1)


if __name__=="__main__":
    main()

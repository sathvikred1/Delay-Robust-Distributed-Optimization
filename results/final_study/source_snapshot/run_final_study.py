"""Execute the prespecified 171-run final study without changing historical data."""
import os
for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import json
from pathlib import Path
from real_workers.final_study import protocol,run_study


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("results/final_study"))
    parser.add_argument("--cache-dir",default="data/cache")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.dry_run:
        print(json.dumps(protocol(),indent=2))
        return
    run_study(args.output,args.cache_dir,args.resume)


if __name__ == "__main__":
    main()

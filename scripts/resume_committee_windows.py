"""Resume the unchanged committee algorithm with Windows file-lock retries."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_committee_agent as runner

parser=argparse.ArgumentParser()
parser.add_argument('--condition',choices=('GT','CDT'),required=True)
parser.add_argument('--iteration',type=int,default=3)
parser.add_argument('--workers',type=int,default=6)
parser.add_argument('--model',default='DeepSeek-V4-Flash-0731')
parser.add_argument('--limit',type=int,default=0)
args=parser.parse_args()
original_write=runner.write


def resilient_write(path,value):
    for attempt in range(30):
        try:
            return original_write(path,value)
        except PermissionError:
            if attempt==29:raise
            time.sleep(0.5)


runner.write=resilient_write
out=ROOT/'output/v3/bench/agent_search'/f'iteration_{args.iteration:02d}'/args.condition
resilient_write(out/'windows_resume_launcher.json',{
    'script':str(Path(__file__).relative_to(ROOT)),
    'sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'change':'Retry transient PermissionError in atomic file replacement; algorithm and cached requests unchanged.'})
runner.run(args)

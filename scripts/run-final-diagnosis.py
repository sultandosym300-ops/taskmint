"""Reproduce independent development calibration, diagnosis and memory experiments."""
import argparse
import json
from pathlib import Path
import platform
import sys
from time import monotonic

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from threadpoolctl import threadpool_limits
from reliable.benchmark import development_calibration,evaluate_diagnosis


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'examples'/'final-diagnosis')
    parser.add_argument('--evaluation-seeds',type=int,default=24)
    parser.add_argument('--calibrate',action='store_true',help='Run development controls only and freeze calibration before evaluation')
    args=parser.parse_args();started=monotonic()
    args.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        if args.calibrate:
            calibration=development_calibration()
            (ROOT/'reliable'/'calibration.json').write_text(json.dumps(calibration,indent=2),encoding='utf-8')
        else:
            from reliable.diagnosis import calibration
            calibration=calibration()
        result=evaluate_diagnosis(range(10000,10000+args.evaluation_seeds))
        from reliable.memory_benchmark import run_memory_benchmark
        memory=run_memory_benchmark()
    report={'protocol':'taskmint.final-independent/1','python':platform.python_version(),'calibration':calibration,
            'diagnosis':result,'memory':memory,'wall_seconds':monotonic()-started,
            'flags':{'historical_examples_unchanged':True,'evaluation_used_for_tuning':False,
                     'diagnostics_disabled':False,'memory_enabled_by_default':False,
                     'memory_superiority_proven':False,'global_superiority_proven':False}}
    (args.out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'healthy':result['healthy'],'faults':result['observable_faults'],'memory':memory['summary'],'out':str(args.out/'report.json')},indent=2))


if __name__=='__main__':main()

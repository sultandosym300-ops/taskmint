"""Measure deterministic research-intelligence cost against history size."""
import json
from pathlib import Path
import sys
import time
import tracemalloc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.engine import SEARCH
from research.intelligence import choose_next


def measure():
    output=[]
    candidates=list(SEARCH)
    for count in (0, 10, 100, 1000, 5000):
        history=[{"params":candidates[i % len(candidates)], "validation_gain":((i % 17)-8)/100,
                  "cpu_seconds":.01 + (i % 7)/1000, "seed":i, "completed":True}
                 for i in range(count)]
        choose_next(candidates, history, 60., seed=123)
        timings=[]
        tracemalloc.start()
        for _ in range(20):
            start=time.perf_counter(); choose_next(candidates, history, 60., seed=123)
            timings.append((time.perf_counter()-start)*1000)
        _, peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
        output.append({"history_records":count,"candidate_count":len(candidates),
                       "iterations":len(timings),"median_ms":sorted(timings)[len(timings)//2],
                       "max_ms":max(timings),"tracemalloc_peak_bytes":peak})
    return {"protocol":"taskmint.phase4-decision-overhead/1","fixture":"synthetic validation-only history; performance only, not efficacy evidence",
            "measurements":output,"limitations":["Single local Windows run; Python allocations only, not process RSS.","History records are intentionally simple; production memory loading/SQLite cost is excluded.","No model training or test data used."]}

if __name__ == "__main__":
    result=measure(); path=Path("examples/phase4-intelligence/performance.json")
    path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))

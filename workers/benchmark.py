"""Isolated numeric benchmark child; no uploaded code or pickle execution."""
import logging
import sys

from backend.benchmarks import Benchmarks
from backend.store import Store


def main():
    from threadpoolctl import threadpool_limits
    from research.runner import run_benchmark
    store = Store(sys.argv[1])
    jobs = Benchmarks(store)
    with store.conn() as db:
        import json
        row = db.execute('SELECT config,memory_snapshot FROM research_runs WHERE id=?', (sys.argv[2],)).fetchone()
    try:
        with threadpool_limits(limits=1):
            config=json.loads(row['config'])
            if config.get('protocol') in ('autonomy','platform10','worlds10'):
                from backend.autonomy import execute_job
                execute=lambda config,memory,emit: execute_job(store,sys.argv[2],config,memory,emit)
            elif config.get('protocol')=='repair3':
                from repair3.runner import run_study
                execute=run_study
            else:
                execute=run_benchmark
            result = execute(config, json.loads(row['memory_snapshot']),
                                   lambda event: jobs.emit(sys.argv[2], event))
        jobs.finish(sys.argv[2], result=result)
    except InterruptedError:
        pass
    except Exception:
        logging.exception('Benchmark execution failed')
        jobs.finish(sys.argv[2], error='Benchmark failed; inspect the local service log for details')


if __name__ == '__main__':
    main()

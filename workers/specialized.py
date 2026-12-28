"""Legacy specialized protocols, kept outside the Phase 5 research benchmark worker."""
import json
import logging
import sys

from backend.benchmarks import Benchmarks
from backend.store import Store


def main():
    store = Store(sys.argv[1])
    jobs = Benchmarks(store)
    with store.conn() as db:
        row = db.execute('SELECT config,memory_snapshot FROM research_runs WHERE id=?', (sys.argv[2],)).fetchone()
    if row is None:
        raise SystemExit('Unknown specialized run')
    try:
        config = json.loads(row['config'])
        memory = json.loads(row['memory_snapshot'])
        if config.get('protocol') in ('autonomy', 'platform10', 'worlds10'):
            from backend.autonomy import execute_job
            execute = lambda c, m, emit: execute_job(store, sys.argv[2], c, m, emit)
        elif config.get('protocol') == 'repair3':
            from repair3.runner import run_study
            execute = run_study
        else:
            raise ValueError('Unsupported specialized protocol')
        result = execute(config, memory, lambda event: jobs.emit(sys.argv[2], event))
        jobs.finish(sys.argv[2], result=result)
    except InterruptedError:
        pass
    except Exception:
        logging.exception('Specialized experiment execution failed')
        jobs.finish(sys.argv[2], error='Specialized experiment failed; inspect the local service log')


if __name__ == '__main__':
    main()

"""Single-worker queue, process termination and wall-clock limits."""
import logging
import os
import subprocess
import sys
from pathlib import Path
from threading import Event, Thread
from time import monotonic

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]


def resource_violation(process, cpu_seconds, memory_bytes=3_000_000_000, child_limit=4):
    children = process.children(recursive=True)
    if len(children) > child_limit:
        return 'Worker child process limit exceeded'
    family = [process, *children]
    if sum(p.memory_info().rss for p in family) > memory_bytes:
        return 'Worker memory ceiling exceeded'
    if sum(p.cpu_times().user + p.cpu_times().system for p in family) > cpu_seconds:
        return 'Worker CPU ceiling exceeded'
    return None


def inspect_resources(child, cpu_seconds):
    import psutil
    try:
        return resource_violation(psutil.Process(child.pid), cpu_seconds)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return None


def terminate_family(child):
    import psutil
    try:
        children = psutil.Process(child.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    for process in reversed(children):
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    if child.poll() is None:
        child.kill()
    child.wait(timeout=4)


def benchmark_worker_environment(parent=None):
    """Copy runtime settings without forwarding reusable evaluator credentials."""
    env = dict(os.environ if parent is None else parent)
    for name in tuple(env):
        if name.startswith("TASKMINT_EVALUATOR_") and any(part in name for part in ("TOKEN", "SECRET", "KEY")):
            env.pop(name, None)
    return env


class Supervisor:
    def __init__(self, store):
        self.store = store
        self.stop = Event()
        self.thread = Thread(target=self.loop, daemon=True, name="taskmint-supervisor")

    def start(self):
        self.store.setup()
        self.lease = self.store.acquire_supervisor()
        try:
            self.store.recover()
            from backend.benchmarks import Benchmarks
            Benchmarks(self.store).recover()
            from research.orchestrator import Orchestrator
            Orchestrator(self.store).recover_expired_all()
            self.thread.start()
        except Exception:
            self.lease.close()
            raise

    def close(self):
        self.stop.set()
        self.thread.join(timeout=12)
        if self.thread.is_alive():
            log.error("Worker supervisor did not exit during shutdown")
        else:
            self.lease.close()

    def loop(self):
        while not self.stop.is_set():
            job = None
            try:
                job = self.store.claim()
                if job:
                    self.execute(job)
                else:
                    from backend.benchmarks import Benchmarks
                    benchmark = Benchmarks(self.store).claim()
                    if benchmark:
                        self.execute_benchmark(benchmark)
            except Exception:
                log.exception("Experiment supervisor failure")
                if job:
                    self.store.transition(job["id"], "failed", "Unable to start or supervise the worker")
            self.stop.wait(.15)

    def execute_benchmark(self, job):
        from backend.benchmarks import Benchmarks
        jobs = Benchmarks(self.store)
        from backend.process_limits import CapabilityUnavailable, launch_limited
        env = benchmark_worker_environment()
        for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            env[name] = '1'
        config = job['config']
        if config.get('protocol') in ('autonomy','platform10','worlds10'):
            allowance = min(max(float(config.get('seconds',60)),1),600) + 45
        else:
            allowance = len(config['datasets']) * len(config['seeds']) * (len(config['methods']) + int(config['memory_warmup'])) * config['seconds'] + 60
        if config.get('protocol')=='repair3':
            from repair3.runner import estimate_case_count
            donors=4*len(config['families']) if config['memory_warmup'] else 0
            allowance=(estimate_case_count(config)*len(config['methods'])+donors)*config['seconds']+120
        deadline = monotonic() + allowance
        process_limit = None
        try:
            command = [sys.executable, '-m', 'workers.benchmark', str(self.store.path), job['id']]
            if config.get('hard_memory_limit_bytes'):
                child, process_limit = launch_limited(command, cwd=ROOT, env=env,
                    memory_bytes=int(config['hard_memory_limit_bytes']), cpu_seconds=float(config.get('hard_cpu_seconds', allowance)))
            else:
                child = subprocess.Popen(command, cwd=ROOT, env=env)
        except CapabilityUnavailable as exc:
            log.error('Hard process-tree limits unavailable for benchmark %s: %s', job['id'], exc)
            jobs.finish(job['id'], error='Required OS process-tree resource enforcement is unavailable; worker was not started')
            return
        except OSError:
            log.exception('Unable to start the research worker')
            jobs.finish(job['id'], error='Unable to start the local research worker')
            return
        try:
            while child.poll() is None:
                if self.stop.wait(.15) or monotonic() >= deadline:
                    jobs.finish(job['id'], error='Service stopped or total benchmark ceiling exceeded')
                    break
                if jobs.state(job['id']) != 'running':
                    break
                violation = inspect_resources(child, allowance)
                if violation:
                    jobs.finish(job['id'], error=violation)
                    break
        finally:
            terminate_family(child)
            if process_limit:
                process_limit.close()
        jobs.finish(job['id'], error='Benchmark worker exited before completing its report')

    def execute(self, job):
        ident = job["id"]
        env = os.environ.copy()
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[name] = "1"
        deadline = monotonic() + job["config"]["seconds"] + 4
        child = subprocess.Popen([sys.executable, "-m", "workers.job", str(self.store.path), ident],
                                 cwd=ROOT, env=env)
        try:
            while child.poll() is None:
                if self.stop.wait(.16):
                    self.store.transition(ident, "failed", "Local service stopped during training")
                    break
                if self.store.run(ident, after=2**62)["state"] != "running":
                    break
                if monotonic() >= deadline:
                    self.store.transition(ident, "failed", "Worker exceeded its wall-clock budget")
                    break
                violation = inspect_resources(child, job['config']['seconds']+4)
                if violation:
                    self.store.transition(ident,'failed',violation)
                    break
        finally:
            terminate_family(child)
        self.store.transition(ident, "failed", "Worker exited before completing the report")

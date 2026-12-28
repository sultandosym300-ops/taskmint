from backend.benchmarks import Benchmarks
from backend.store import Store
from workers.supervisor import Supervisor


def test_benchmark_dispatch_fails_closed_without_linux_isolation_runtime(tmp_path):
    store = Store(tmp_path / "benchmark.db", owner="owner")
    store.setup()
    with store.conn() as db:
        db.execute("INSERT INTO users(id,email,password,created) VALUES (?,?,?,?)",
                   ("owner", "owner@example.test", "x", "now"))
    jobs = Benchmarks(store)
    created = jobs.create({"datasets": ["wine"], "seeds": [7], "methods": ["original", "finetune"],
                           "trials": 1, "epochs": 2, "seconds": 1., "hidden": 8,
                           "metric": "auto", "memory_warmup": False})
    claimed = jobs.claim()
    Supervisor(store).execute_benchmark(claimed)
    result = jobs.get(created["id"])
    assert result["state"] == "failed"
    assert "Secure benchmark dispatch requires the dedicated Linux controller identity UID 10001" in result["error"]
    assert result["result"] is None

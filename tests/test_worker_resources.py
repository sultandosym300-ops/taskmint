from types import SimpleNamespace
from workers.supervisor import resource_violation


def test_worker_cpu_ram_and_child_process_limits():
    class Process:
        def children(self,recursive):return [SimpleNamespace(memory_info=lambda:SimpleNamespace(rss=100),cpu_times=lambda:SimpleNamespace(user=1,system=1))]
        def memory_info(self):return SimpleNamespace(rss=100)
        def cpu_times(self):return SimpleNamespace(user=2,system=2)
    process=Process()
    assert resource_violation(process,10,1000,2) is None
    assert 'memory' in resource_violation(process,10,150,2)
    assert 'CPU' in resource_violation(process,5,1000,2)
    assert 'child' in resource_violation(process,10,1000,0)

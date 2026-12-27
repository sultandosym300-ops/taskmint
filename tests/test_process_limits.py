import os
import sys

import pytest

from backend.process_limits import CapabilityUnavailable, hard_limits_available, launch_limited


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object enforcement test")
def test_windows_job_object_kills_worker_that_exceeds_hard_memory_limit(tmp_path):
    command = [sys.executable, "-c", "x=[]\nwhile True:\n x.append(bytearray(8*1024*1024))"]
    try:
        child, job = launch_limited(command, tmp_path, os.environ.copy(), 96 * 1024 * 1024, cpu_seconds=20)
    except CapabilityUnavailable as exc:
        pytest.fail(f"Windows host could not enforce or verify Job Object: {exc}")
    try:
        code = child.wait(timeout=20)
        assert code != 0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
        job.close()


@pytest.mark.skipif(os.name == "nt", reason="Non-Windows capability reporting")
def test_unconfigured_linux_cgroup_fails_closed():
    assert hard_limits_available()["available"] is False
    with pytest.raises(CapabilityUnavailable):
        launch_limited([sys.executable, "-c", "pass"], ".", os.environ.copy(), 128 * 1024 * 1024)

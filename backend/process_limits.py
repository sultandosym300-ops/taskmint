"""Hard process-tree limits where the operating system can enforce them.

Windows uses a Job Object with aggregate memory and CPU-time limits. Linux is
fail-closed until TaskMint is launched inside a delegated cgroup v2 subtree.
Sampled RSS is not treated as enforcement.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
from ctypes import wintypes


class CapabilityUnavailable(RuntimeError):
    pass


class _IoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class _BasicLimit(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]


class _ExtendedLimit(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _BasicLimit), ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


class WindowsJob:
    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
    JOB_OBJECT_LIMIT_JOB_TIME = 0x00000004
    JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

    def __init__(self, memory_bytes: int, cpu_seconds: float | None = None):
        if os.name != "nt":
            raise CapabilityUnavailable("Windows Job Objects are unavailable on this operating system")
        if type(memory_bytes) is not int or memory_bytes < 16_000_000:
            raise ValueError("A hard memory limit of at least 16 MB is required")
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        self.kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        self.kernel32.SetInformationJobObject.restype = wintypes.BOOL
        self.kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self.kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        self.kernel32.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
        self.kernel32.IsProcessInJob.restype = wintypes.BOOL
        self.kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel32.CloseHandle.restype = wintypes.BOOL
        self.handle = self.kernel32.CreateJobObjectW(None, None)
        if not self.handle:
            raise CapabilityUnavailable(f"CreateJobObjectW failed: {ctypes.get_last_error()}")
        info = _ExtendedLimit()
        info.BasicLimitInformation.LimitFlags = self.JOB_OBJECT_LIMIT_JOB_MEMORY | self.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        info.JobMemoryLimit = memory_bytes
        if cpu_seconds is not None:
            if cpu_seconds <= 0:
                self.close()
                raise ValueError("CPU time limit must be positive")
            info.BasicLimitInformation.LimitFlags |= self.JOB_OBJECT_LIMIT_JOB_TIME
            info.BasicLimitInformation.PerJobUserTimeLimit = int(cpu_seconds * 10_000_000)
        ok = self.kernel32.SetInformationJobObject(self.handle, self.JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                                                    ctypes.byref(info), ctypes.sizeof(info))
        if not ok:
            error = ctypes.get_last_error()
            self.close()
            raise CapabilityUnavailable(f"SetInformationJobObject failed: {error}")

    def assign(self, process: subprocess.Popen):
        if process.poll() is not None:
            raise CapabilityUnavailable("Worker exited before Job Object assignment")
        ok = self.kernel32.AssignProcessToJobObject(self.handle, wintypes.HANDLE(int(process._handle)))
        if not ok:
            error = ctypes.get_last_error()
            process.kill()
            process.wait(timeout=5)
            raise CapabilityUnavailable(f"AssignProcessToJobObject failed; worker was terminated: {error}")
        member = wintypes.BOOL()
        verified = self.kernel32.IsProcessInJob(wintypes.HANDLE(int(process._handle)), self.handle, ctypes.byref(member))
        if not verified or not member.value:
            process.kill()
            process.wait(timeout=5)
            raise CapabilityUnavailable("Job Object membership verification failed; worker was terminated")

    def close(self):
        if getattr(self, "handle", None):
            self.kernel32.CloseHandle(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def hard_limits_available():
    if os.name == "nt":
        return {"available": True, "mechanism": "Windows Job Objects", "scope": "aggregate process-tree memory and CPU time"}
    return {"available": False, "mechanism": None, "reason": "No delegated cgroup v2 subtree is configured; sampled RSS is not a hard limit"}


def launch_limited(command, cwd, env, memory_bytes, cpu_seconds=None):
    if os.name == "nt":
        import sys
        job = WindowsJob(memory_bytes, cpu_seconds)
        try:
            # The bootstrap waits before importing or starting the worker. Assigning it
            # first ensures worker-created descendants inherit the Job Object.
            gate = ("import runpy,sys; sys.stdin.buffer.readline(); a=sys.argv[1:]; "
                    "i=next((n for n,x in enumerate(a) if x in ('-m','-c')),None); "
                    "i is None and (_ for _ in ()).throw(RuntimeError('limited worker requires -m or -c')); "
                    "sys.argv=[a[0],*a[i+2:]]; "
                    "(runpy.run_module(a[i+1],run_name='__main__') if a[i]=='-m' else "
                    "exec(compile(a[i+1],'<limited-worker>','exec'),{'__name__':'__main__'}))")
            child = subprocess.Popen([sys.executable, "-c", gate, *command], cwd=cwd, env=env,
                                     stdin=subprocess.PIPE)
            job.assign(child)
            child.stdin.write(b"go\n")
            child.stdin.flush()
            child.stdin.close()
            return child, job
        except Exception:
            job.close()
            raise
    raise CapabilityUnavailable("Hard process-tree limits are unavailable: configure a delegated cgroup v2 subtree first")

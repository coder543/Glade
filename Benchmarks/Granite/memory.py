"""Public Darwin process accounting and Objective-C autorelease scopes."""
from contextlib import contextmanager
import ctypes
import os
import shutil


class Usage(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in
        ["user_time", "system_time", "idle_wakeups", "interrupt_wakeups", "pageins",
         "wired", "resident", "footprint", "started", "exited"]]


libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
libproc.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
libproc.proc_pid_rusage.restype = ctypes.c_int
objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
objc.objc_autoreleasePoolPush.argtypes = []
objc.objc_autoreleasePoolPush.restype = ctypes.c_void_p
objc.objc_autoreleasePoolPop.argtypes = [ctypes.c_void_p]
objc.objc_autoreleasePoolPop.restype = None


def usage():
    value = Usage()
    if libproc.proc_pid_rusage(os.getpid(), 0, ctypes.byref(value)):
        raise OSError("proc_pid_rusage failed")
    return dict(footprint_bytes=value.footprint, resident_bytes=value.resident,
                local_free_bytes=shutil.disk_usage("/").free)


@contextmanager
def autorelease_pool():
    # An asyncio coroutine resumes on this same event-loop thread. Copy
    # outputs or retain their owning Python wrappers before leaving the scope.
    token = objc.objc_autoreleasePoolPush()
    try:
        yield
    finally:
        objc.objc_autoreleasePoolPop(token)

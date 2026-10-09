"""Public Mach client-task accounting; sample GPU-inclusive footprint together."""
import ctypes
import threading
import time


class MemorySampler:
    def __init__(self,library):
        self.library=ctypes.CDLL(str(library))
        self.maximum=[0]*4
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.run,daemon=True)
        self.thread.start()

    def run(self):
        values=(ctypes.c_uint64*4)()
        while not self.stop.is_set():
            if self.library.kokoro_task_memory(values)==0:
                self.maximum=[max(a,b) for a,b in zip(self.maximum,values)]
            self.stop.wait(.02)

    def finish(self):
        self.stop.set();self.thread.join()
        return dict(zip(['rss_bytes','physical_footprint_bytes','neural_nofootprint_bytes',
                         'accounted_footprint_bytes'],self.maximum))

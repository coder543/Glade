"""Sample public process ledgers and Metal/MLX counters without changing inference."""
import ctypes
import threading
import time

import mlx.core as mx


FIELDS = [
    'client_footprint', 'resident', 'compressed', 'graphics_footprint',
    'graphics_footprint_compressed', 'graphics_nofootprint',
    'graphics_nofootprint_compressed', 'neural_footprint',
    'neural_nofootprint_total', 'device', 'metal_allocated',
    'client_plus_neural_nofootprint', 'client_plus_accelerator_nofootprint',
]


class MemorySampler:
    def __init__(self, library):
        self.library = ctypes.CDLL(str(library))
        self.library.phonon_memory_snapshot.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        self.library.phonon_memory_snapshot.restype = ctypes.c_int
        self.phase = 'initial'
        self.start = time.perf_counter()
        self.records = []
        self.error = None
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.sample()
        self.thread.start()

    def sample(self):
        phase = self.phase
        values = (ctypes.c_uint64 * len(FIELDS))()
        status = self.library.phonon_memory_snapshot(values, len(values))
        if status:
            raise RuntimeError(f'public memory snapshot failed: {status}')
        row = dict(zip(FIELDS, values))
        row.update(phase=phase, seconds=time.perf_counter()-self.start,
                   mlx_active=mx.get_active_memory(), mlx_cache=mx.get_cache_memory(),
                   mlx_peak=mx.get_peak_memory())
        row['mlx_active_plus_cache'] = row['mlx_active']+row['mlx_cache']
        self.records.append(row)

    def set_phase(self, phase):
        # Only the sampler thread reads counters while inference is in progress.
        self.phase = phase

    def _run(self):
        try:
            while not self.stop_event.wait(0.02):
                self.sample()
        except Exception as error:
            self.error = error

    def finish(self):
        self.stop_event.set()
        self.thread.join()
        if self.error:
            raise self.error
        self.sample()
        fields = FIELDS+['mlx_active', 'mlx_cache', 'mlx_peak', 'mlx_active_plus_cache']
        phases = {}
        for phase in dict.fromkeys(r['phase'] for r in self.records):
            rows = [r for r in self.records if r['phase'] == phase]
            phases[phase] = dict(samples=len(rows),
                peak_bytes={key: max(r[key] for r in rows) for key in fields},
                at_peak_total=max(rows, key=lambda r: r['client_plus_accelerator_nofootprint']),
                last=rows[-1])
        return dict(interval_target_seconds=0.02, samples=len(self.records),
            maximum_sample_gap_seconds=max((b['seconds']-a['seconds'] for a,b in zip(self.records,self.records[1:])),default=0),
            phases=phases, records=self.records,
            scope='Public task_vm_info physical footprint plus simultaneous neural/graphics no-footprint attribution. Metal currentAllocatedSize and MLX active/cache are overlapping allocation counters, not additional bytes to add to footprint. Excludes unattributed system/driver allocations. Peaks in different columns must not be added.')

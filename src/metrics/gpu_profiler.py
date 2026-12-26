import threading
import time


class GPUProfiler:
    """Polls NVIDIA GPU peak VRAM and utilization using nvidia-ml-py (pynvml)."""

    def __init__(self, device_index: int = 0, interval: float = 0.1):
        self.device_index = device_index
        self.interval = interval
        self.peak_vram_mb = 0.0
        self.utils: list[float] = []
        self._running = False
        self._available = False
        self._thread = None

        try:
            import pynvml
            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            self._available = True
        except Exception:
            self._available = False

    def _poll(self):
        while self._running:
            mem = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            util = self._pynvml.nvmlDeviceGetUtilizationRates(self._handle)
            self.peak_vram_mb = max(self.peak_vram_mb, mem.used / (1024 ** 2))
            self.utils.append(float(util.gpu))
            time.sleep(self.interval)

    def start(self):
        self.peak_vram_mb = 0.0
        self.utils = []
        if not self._available:
            return
        self._running = True
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        if not self._available:
            return {"peak_vram_mb": 0.0, "avg_gpu_util_pct": 0.0}
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        avg_util = sum(self.utils) / len(self.utils) if self.utils else 0.0
        return {
            "peak_vram_mb": round(self.peak_vram_mb, 1),
            "avg_gpu_util_pct": round(avg_util, 1),
        }
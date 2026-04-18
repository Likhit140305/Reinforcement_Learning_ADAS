import multiprocessing as mp
import numpy as np
from typing import Tuple

class SharedMemoryManager:
    def __init__(self, buffer_size: int = 1024):
        self.buffer_size = buffer_size
        self.shm = mp.shared_memory.SharedMemory(create=True, size=buffer_size)
        self.lock = mp.Lock()

    def write(self, data: np.ndarray) -> bool:
        with self.lock:
            np.copyto(np.ndarray(self.buffer_size, dtype=np.uint8, buffer=self.shm.buf), data)
            return True

    def read(self) -> np.ndarray:
        with self.lock:
            return np.copy(np.ndarray(self.buffer_size, dtype=np.uint8, buffer=self.shm.buf))

    def cleanup(self):
        self.shm.close()
        self.shm.unlink()
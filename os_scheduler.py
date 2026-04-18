import threading
import time
from config import SYSTEM_CONFIG

class ADASScheduler:
    def __init__(self):
        self.tasks = []
        self.time_quantum = SYSTEM_CONFIG['scheduler']['time_quantum']
        self.stop_event = threading.Event()
        
    def add_task(self, task_func, priority=0):
        self.tasks.append((priority, task_func))
        self.tasks.sort(key=lambda x: x[0])  # Sort by priority
        
    def run(self):
        while not self.stop_event.is_set():
            for _, task in self.tasks:
                start = time.time()
                task()
                elapsed = time.time() - start
                sleep_time = max(0, self.time_quantum - elapsed)
                time.sleep(sleep_time)
                
    def stop(self):
        self.stop_event.set()
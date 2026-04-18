import time
import threading
import psutil
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Any
from collections import deque
import os


class TaskTimingAnalyzer:
    """
    Analyzes task execution timing for WCET (Worst-Case Execution Time) measurement.
    """
    def __init__(self):
        self.tasks = {}
        self.current_task = None
        self.current_start_time = None
        
    def task_start(self, task_id: str):
        """Record task start time"""
        self.current_task = task_id
        self.current_start_time = time.perf_counter_ns()  # Use high-precision counter
        
    def task_end(self, task_id: str):
        """Record task end time"""
        if self.current_task != task_id or self.current_start_time is None:
            print(f"Warning: Task end mismatch - expected {self.current_task}, got {task_id}")
            return
            
        end_time = time.perf_counter_ns()
        duration_ns = end_time - self.current_start_time
        
        if task_id not in self.tasks:
            self.tasks[task_id] = {
                'samples': [],
                'min': float('inf'),
                'max': 0,
                'avg': 0,
                'total_samples': 0
            }
            
        # Add measurement
        task_info = self.tasks[task_id]
        task_info['samples'].append(duration_ns)
        task_info['total_samples'] += 1
        
        # Limit samples to last 1000
        if len(task_info['samples']) > 1000:
            task_info['samples'].pop(0)
            
        # Update statistics
        task_info['min'] = min(task_info['min'], duration_ns)
        task_info['max'] = max(task_info['max'], duration_ns)
        task_info['avg'] = sum(task_info['samples']) / len(task_info['samples'])
        
        # Reset current task
        self.current_task = None
        self.current_start_time = None
        
    def get_wcet(self, task_id: str) -> Dict:
        """Get worst-case execution time statistics for a task"""
        if task_id not in self.tasks:
            return {
                'wcet_ns': 0,
                'avg_ns': 0,
                'min_ns': 0,
                'samples': 0
            }
            
        task_info = self.tasks[task_id]
        return {
            'wcet_ns': task_info['max'],
            'avg_ns': task_info['avg'],
            'min_ns': task_info['min'],
            'samples': task_info['total_samples'],
            'wcet_ms': task_info['max'] / 1_000_000,
            'avg_ms': task_info['avg'] / 1_000_000,
            'min_ms': task_info['min'] / 1_000_000
        }
        
    def get_all_wcet(self) -> Dict[str, Dict]:
        """Get WCET statistics for all tasks"""
        return {task_id: self.get_wcet(task_id) for task_id in self.tasks}
    
    def generate_timing_report(self) -> Dict:
        """Generate a comprehensive timing report"""
        all_wcet = self.get_all_wcet()
        
        # Find task with highest WCET
        if all_wcet:
            max_wcet_task = max(all_wcet.items(), key=lambda x: x[1]['wcet_ns'])
            max_wcet_task_id, max_wcet_info = max_wcet_task
        else:
            max_wcet_task_id, max_wcet_info = None, None
            
        return {
            'num_tasks': len(self.tasks),
            'total_samples': sum(task['total_samples'] for task in self.tasks.values()),
            'max_wcet_task': max_wcet_task_id,
            'max_wcet_ms': max_wcet_info['wcet_ms'] if max_wcet_info else 0,
            'task_wcet': all_wcet
        }
    
    def plot_timing_distribution(self, task_id: str = None, output_file: str = None):
        """
        Plot execution time distribution for a task or all tasks.
        
        Args:
            task_id: Specific task to plot, or None for all tasks
            output_file: File to save plot to, or None to display
        """
        import matplotlib.pyplot as plt
        
        if task_id is not None:
            # Plot single task
            if task_id not in self.tasks:
                print(f"Task {task_id} not found")
                return
                
            task_info = self.tasks[task_id]
            samples_ms = [s / 1_000_000 for s in task_info['samples']]
            
            plt.figure(figsize=(10, 6))
            plt.hist(samples_ms, bins=30)
            plt.title(f"Execution Time Distribution for Task '{task_id}'")
            plt.xlabel("Execution Time (ms)")
            plt.ylabel("Frequency")
            
            # Add statistics
            plt.axvline(task_info['min'] / 1_000_000, color='g', linestyle='dashed', 
                      linewidth=2, label=f"Min: {task_info['min']/1_000_000:.2f} ms")
            plt.axvline(task_info['avg'] / 1_000_000, color='b', linestyle='dashed', 
                      linewidth=2, label=f"Avg: {task_info['avg']/1_000_000:.2f} ms")
            plt.axvline(task_info['max'] / 1_000_000, color='r', linestyle='dashed', 
                      linewidth=2, label=f"WCET: {task_info['max']/1_000_000:.2f} ms")
            
            plt.legend()
            
        else:
            # Plot all tasks
            plt.figure(figsize=(12, 8))
            
            # Convert to milliseconds and get max for scale
            task_wcets = [(task_id, info['wcet_ns'] / 1_000_000) 
                         for task_id, info in self.tasks.items()]
            task_avgs = [(task_id, info['avg'] / 1_000_000) 
                        for task_id, info in self.tasks.items()]
            
            # Sort by WCET
            task_wcets.sort(key=lambda x: x[1], reverse=True)
            
            # Get task IDs and values
            task_ids = [t[0] for t in task_wcets]
            wcet_values = [t[1] for t in task_wcets]
            avg_values = [next(avg for tid, avg in task_avgs if tid == task_id) 
                         for task_id in task_ids]
            
            # Create bar chart
            x = np.arange(len(task_ids))
            width = 0.35
            
            plt.bar(x - width/2, wcet_values, width, label='WCET')
            plt.bar(x + width/2, avg_values, width, label='Average')
            
            plt.xlabel('Task')
            plt.ylabel('Execution Time (ms)')
            plt.title('Task Execution Times')
            plt.xticks(x, task_ids, rotation=45, ha='right')
            plt.legend()
            
            plt.tight_layout()
        
        if output_file:
            plt.savefig(output_file)
        else:
            plt.show()


class CPUUtilizationMonitor:
    """
    Monitors CPU utilization of the ADAS process and system overall.
    """
    def __init__(self, window_size: int = 60):
        self.process = psutil.Process()
        self.window_size = window_size
        self.process_cpu_percent = deque(maxlen=window_size)
        self.system_cpu_percent = deque(maxlen=window_size)
        self.timestamps = deque(maxlen=window_size)
        self.running = False
        self.monitor_thread = None
        
    def start_monitoring(self, interval_sec: float = 0.5):
        """Start CPU utilization monitoring"""
        if self.running:
            return
            
        self.running = True
        
        def monitor_loop():
            while self.running:
                try:
                    # Get process CPU percent
                    proc_percent = self.process.cpu_percent()
                    
                    # Get system CPU percent
                    sys_percent = psutil.cpu_percent()
                    
                    # Record data
                    self.process_cpu_percent.append(proc_percent)
                    self.system_cpu_percent.append(sys_percent)
                    self.timestamps.append(time.time())
                    
                    time.sleep(interval_sec)
                except Exception as e:
                    print(f"Error in CPU monitoring: {e}")
                    
        self.monitor_thread = threading.Thread(target=monitor_loop)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
        
    def stop_monitoring(self):
        """Stop CPU utilization monitoring"""
        self.running = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=1.0)
            
    def get_utilization_report(self) -> Dict:
        """Get CPU utilization report"""
        if not self.process_cpu_percent or not self.system_cpu_percent:
            return {
                'avg_process_cpu': 0,
                'max_process_cpu': 0,
                'avg_system_cpu': 0,
                'process_cores_equivalent': 0,
                'samples': 0
            }
            
        num_cores = psutil.cpu_count()
        
        return {
            'avg_process_cpu': np.mean(self.process_cpu_percent),
            'max_process_cpu': np.max(self.process_cpu_percent),
            'avg_system_cpu': np.mean(self.system_cpu_percent),
            'max_system_cpu': np.max(self.system_cpu_percent),
            'process_cores_equivalent': np.mean(self.process_cpu_percent) / 100 * num_cores,
            'samples': len(self.process_cpu_percent),
            'duration': self.timestamps[-1] - self.timestamps[0] if len(self.timestamps) > 1 else 0,
            'num_cores': num_cores
        }
    
    def plot_utilization(self, output_file: str = None):
        """
        Plot CPU utilization over time.
        
        Args:
            output_file: File to save plot to, or None to display
        """
        if not self.timestamps or len(self.timestamps) < 2:
            print("Not enough data to plot")
            return
            
        # Convert timestamps to relative time (seconds from start)
        start_time = self.timestamps[0]
        rel_times = [t - start_time for t in self.timestamps]
        
        plt.figure(figsize=(12, 6))
        plt.plot(rel_times, self.process_cpu_percent, label='ADAS Process')
        plt.plot(rel_times, self.system_cpu_percent, label='System Total')
        
        plt.title('CPU Utilization Over Time')
        plt.xlabel('Time (seconds)')
        plt.ylabel('CPU Utilization (%)')
        plt.legend()
        plt.grid(True)
        
        if output_file:
            plt.savefig(output_file)
        else:
            plt.show()


class MemoryUsageMonitor:
    """
    Monitors memory usage of the ADAS process.
    """
    def __init__(self, window_size: int = 60):
        self.process = psutil.Process()
        self.window_size = window_size
        self.rss_memory = deque(maxlen=window_size)  # Resident Set Size
        self.vms_memory = deque(maxlen=window_size)  # Virtual Memory Size
        self.timestamps = deque(maxlen=window_size)
        self.running = False
        self.monitor_thread = None
        
        # Store stack info if available
        self.stack_info = {}
        
    def start_monitoring(self, interval_sec: float = 1.0, track_stacks: bool = False):
        """
        Start memory usage monitoring
        
        Args:
            interval_sec: Monitoring interval in seconds
            track_stacks: Whether to track stack usage (Linux only)
        """
        if self.running:
            return
            
        self.running = True
        
        def monitor_loop():
            while self.running:
                try:
                    # Get memory info
                    mem_info = self.process.memory_info()
                    
                    # Record data
                    self.rss_memory.append(mem_info.rss)
                    self.vms_memory.append(mem_info.vms)
                    self.timestamps.append(time.time())
                    
                    # Track stack usage if enabled (Linux only)
                    if track_stacks and hasattr(os, 'getpid') and os.name == 'posix':
                        try:
                            # This only works on Linux and requires specific permissions
                            with open(f"/proc/{os.getpid()}/maps", 'r') as f:
                                maps = f.readlines()
                                
                            # Extract stack info
                            for line in maps:
                                if '[stack]' in line:
                                    parts = line.split()
                                    addr_range = parts[0].split('-')
                                    start = int(addr_range[0], 16)
                                    end = int(addr_range[1], 16)
                                    size = end - start
                                    self.stack_info = {
                                        'start': start,
                                        'end': end,
                                        'size': size,
                                        'size_kb': size / 1024
                                    }
                                    break
                        except Exception as e:
                            pass  # Ignore errors in stack tracking
                    
                    time.sleep(interval_sec)
                except Exception as e:
                    print(f"Error in memory monitoring: {e}")
                    
        self.monitor_thread = threading.Thread(target=monitor_loop)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
        
    def stop_monitoring(self):
        """Stop memory usage monitoring"""
        self.running = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=1.0)
            
    def get_memory_report(self) -> Dict:
        """Get memory usage report"""
        if not self.rss_memory:
            return {
                'avg_rss_mb': 0,
                'max_rss_mb': 0,
                'current_rss_mb': 0,
                'samples': 0,
                'stack_size_kb': 0
            }
            
        # Convert to MB
        rss_mb = [rss / (1024 * 1024) for rss in self.rss_memory]
        vms_mb = [vms / (1024 * 1024) for vms in self.vms_memory]
        
        return {
            'avg_rss_mb': np.mean(rss_mb),
            'max_rss_mb': np.max(rss_mb),
            'current_rss_mb': rss_mb[-1] if rss_mb else 0,
            'avg_vms_mb': np.mean(vms_mb),
            'max_vms_mb': np.max(vms_mb),
            'samples': len(self.rss_memory),
            'duration': self.timestamps[-1] - self.timestamps[0] if len(self.timestamps) > 1 else 0,
            'stack_size_kb': self.stack_info.get('size_kb', 0)
        }
#Process_manager
import os
import signal
import time
import platform
import threading
import multiprocessing as mp
import queue
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from enum import Enum, auto


class TaskPriority(Enum):
    """Priority levels for tasks, following RTOS conventions"""
    CRITICAL = 0    # Highest priority, for safety-critical tasks
    HIGH = 1        # High priority for time-sensitive tasks
    NORMAL = 2      # Normal priority for regular operational tasks
    LOW = 3         # Low priority for background tasks
    IDLE = 4        # Lowest priority, for tasks that can wait


class TaskStatus(Enum):
    """Possible states for a task"""
    READY = auto()      # Task is ready to run
    RUNNING = auto()    # Task is currently running
    BLOCKED = auto()    # Task is waiting for a resource
    SUSPENDED = auto()  # Task is suspended
    TERMINATED = auto() # Task has terminated


@dataclass
class TaskMetrics:
    """Performance metrics for a task"""
    avg_execution_time: float = 0.0
    min_execution_time: float = float('inf')
    max_execution_time: float = 0.0
    deadline_misses: int = 0
    total_executions: int = 0
    last_execution_time: float = 0.0


@dataclass
class Task:
    """Representation of a schedulable task"""
    id: str
    function: Callable
    priority: TaskPriority
    period_ms: int               # Period in milliseconds (0 for aperiodic)
    deadline_ms: int             # Deadline in milliseconds
    args: Tuple = ()             # Arguments to pass to the function
    kwargs: Dict[str, Any] = None  # Keyword arguments to pass to the function
    status: TaskStatus = TaskStatus.READY
    next_release_time: float = 0.0
    metrics: TaskMetrics = None

    def __post_init__(self):
        if self.kwargs is None:
            self.kwargs = {}
        if self.metrics is None:
            self.metrics = TaskMetrics()


class ResourceManager:
    """Manages access to shared resources"""
    def __init__(self):
        self.resources = {}
        self.resource_locks = {}
        
    def register_resource(self, resource_id: str, resource: Any):
        """Register a resource with the manager"""
        self.resources[resource_id] = resource
        self.resource_locks[resource_id] = threading.RLock()
        
    def acquire(self, resource_id: str, timeout: float = None) -> bool:
        """Acquire a lock on a resource"""
        if resource_id not in self.resource_locks:
            raise ValueError(f"Resource '{resource_id}' not registered")
        return self.resource_locks[resource_id].acquire(blocking=True, timeout=timeout)
        
    def release(self, resource_id: str):
        """Release a lock on a resource"""
        if resource_id not in self.resource_locks:
            raise ValueError(f"Resource '{resource_id}' not registered")
        self.resource_locks[resource_id].release()
        
    def get_resource(self, resource_id: str) -> Any:
        """Get a resource by ID"""
        if resource_id not in self.resources:
            raise ValueError(f"Resource '{resource_id}' not registered")
        return self.resources[resource_id]
        
    def __enter__(self):
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        # Release all locks held by this thread
        for lock in self.resource_locks.values():
            while lock._is_owned():
                lock.release()


class MessageType(Enum):
    """Types of inter-process messages"""
    COMMAND = auto()
    DATA = auto()
    STATUS = auto()
    ERROR = auto()


@dataclass
class Message:
    """Inter-process message structure"""
    type: MessageType
    sender: str
    receiver: str
    content: Any
    timestamp: float = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()


class MessageBroker:
    """Handles inter-process communication"""
    def __init__(self):
        self.queues = {}
        self.subscribers = {}
        
    def register_queue(self, queue_id: str):
        """Register a new message queue"""
        if queue_id in self.queues:
            return
        self.queues[queue_id] = mp.Queue()
        self.subscribers[queue_id] = set()
        
    def subscribe(self, queue_id: str, subscriber_id: str):
        """Subscribe to messages on a queue"""
        if queue_id not in self.queues:
            self.register_queue(queue_id)
        self.subscribers[queue_id].add(subscriber_id)
        
    def unsubscribe(self, queue_id: str, subscriber_id: str):
        """Unsubscribe from messages on a queue"""
        if queue_id in self.subscribers:
            self.subscribers[queue_id].discard(subscriber_id)
        
    def send_message(self, message: Message):
        """Send a message to a specific receiver"""
        if message.receiver not in self.queues:
            self.register_queue(message.receiver)
        self.queues[message.receiver].put(message)
        
    def broadcast_message(self, queue_id: str, message: Message):
        """Broadcast a message to all subscribers of a queue"""
        if queue_id not in self.queues:
            return
        for subscriber in self.subscribers[queue_id]:
            msg = Message(
                type=message.type,
                sender=message.sender,
                receiver=subscriber,
                content=message.content,
                timestamp=message.timestamp
            )
            self.send_message(msg)
            
    def receive_message(self, queue_id: str, timeout: float = 0) -> Optional[Message]:
        """Receive a message from a queue"""
        if queue_id not in self.queues:
            return None
        try:
            return self.queues[queue_id].get(timeout=timeout)
        except queue.Empty:
            return None


class FaultType(Enum):
    """Types of faults that can be detected"""
    DEADLINE_MISS = auto()
    EXECUTION_ERROR = auto()
    RESOURCE_CONTENTION = auto()
    MEMORY_LEAK = auto()
    CPU_OVERLOAD = auto()


@dataclass
class FaultEvent:
    """Representation of a detected fault"""
    type: FaultType
    source: str
    timestamp: float
    details: Dict[str, Any]
    severity: int  # 1-5, with 5 being most severe


class FaultMonitor:
    """Monitors for and handles system faults"""
    def __init__(self, message_broker: MessageBroker):
        self.message_broker = message_broker
        self.handlers = {}
        self.fault_log = []
        
    def register_handler(self, fault_type: FaultType, handler: Callable[[FaultEvent], None]):
        """Register a handler for a specific fault type"""
        if fault_type not in self.handlers:
            self.handlers[fault_type] = []
        self.handlers[fault_type].append(handler)
        
    def report_fault(self, fault: FaultEvent):
        """Report a fault for handling"""
        self.fault_log.append(fault)
        
        # Notify subscribers
        message = Message(
            type=MessageType.ERROR,
            sender="fault_monitor",
            receiver="system",
            content=fault
        )
        self.message_broker.broadcast_message("system_faults", message)
        
        # Call registered handlers
        if fault.type in self.handlers:
            for handler in self.handlers[fault.type]:
                try:
                    handler(fault)
                except Exception as e:
                    print(f"Error in fault handler: {e}")


class SchedulingPolicy(Enum):
    """Available scheduling policies"""
    FIXED_PRIORITY = auto()  # Fixed priority preemptive scheduling
    RATE_MONOTONIC = auto()  # Rate Monotonic Scheduling
    EDF = auto()             # Earliest Deadline First
    ROUND_ROBIN = auto()     # Round Robin with time quantum


class RTScheduler:
    """Real-time task scheduler"""
    def __init__(self, policy: SchedulingPolicy = SchedulingPolicy.FIXED_PRIORITY,
                 time_quantum_ms: int = 10):
        self.tasks = {}
        self.policy = policy
        self.time_quantum_ms = time_quantum_ms
        self.stop_event = threading.Event()
        self.current_task = None
        self.fault_monitor = None
        
    def set_fault_monitor(self, monitor: FaultMonitor):
        """Set the fault monitor for deadline miss reporting"""
        self.fault_monitor = monitor
        
    def add_task(self, task: Task):
        """Add a task to the scheduler"""
        self.tasks[task.id] = task
        # For Rate Monotonic, set priority based on period
        if self.policy == SchedulingPolicy.RATE_MONOTONIC and task.period_ms > 0:
            # Shorter period = higher priority
            task.priority = TaskPriority(max(0, min(4, int(task.period_ms / 100))))
        
    def remove_task(self, task_id: str):
        """Remove a task from the scheduler"""
        if task_id in self.tasks:
            del self.tasks[task_id]
        
    def _get_next_task(self) -> Optional[Task]:
        """Get the next task to execute based on the scheduling policy"""
        current_time = time.time() * 1000  # Convert to ms
        
        ready_tasks = [task for task in self.tasks.values() 
                      if task.status == TaskStatus.READY and
                         task.next_release_time <= current_time]
        
        if not ready_tasks:
            return None
            
        if self.policy == SchedulingPolicy.FIXED_PRIORITY:
            # Choose the task with highest priority (lowest enum value)
            return min(ready_tasks, key=lambda t: t.priority.value)
            
        elif self.policy == SchedulingPolicy.RATE_MONOTONIC:
            # Choose the task with shortest period
            return min(ready_tasks, key=lambda t: t.period_ms if t.period_ms > 0 else float('inf'))
            
        elif self.policy == SchedulingPolicy.EDF:
            # Choose the task with earliest deadline
            task_deadlines = {task: task.next_release_time + task.deadline_ms for task in ready_tasks}
            return min(ready_tasks, key=lambda t: task_deadlines[t])
            
        elif self.policy == SchedulingPolicy.ROUND_ROBIN:
            # Just take the first task
            return ready_tasks[0]
            
        return None
        
    def _update_task_metrics(self, task: Task, execution_time: float):
        """Update performance metrics for a task"""
        task.metrics.last_execution_time = execution_time
        task.metrics.total_executions += 1
        
        # Running average
        task.metrics.avg_execution_time = (
            (task.metrics.avg_execution_time * (task.metrics.total_executions - 1) + execution_time) / 
            task.metrics.total_executions
        )
        
        # Min/max
        task.metrics.min_execution_time = min(task.metrics.min_execution_time, execution_time)
        task.metrics.max_execution_time = max(task.metrics.max_execution_time, execution_time)
        
        # Check for deadline miss
        if execution_time > task.deadline_ms:
            task.metrics.deadline_misses += 1
            
            # Report to fault monitor if available
            if self.fault_monitor:
                fault = FaultEvent(
                    type=FaultType.DEADLINE_MISS,
                    source=task.id,
                    timestamp=time.time(),
                    details={
                        "execution_time": execution_time,
                        "deadline": task.deadline_ms,
                        "overrun": execution_time - task.deadline_ms
                    },
                    severity=min(5, int(execution_time / task.deadline_ms * 3))
                )
                self.fault_monitor.report_fault(fault)
        
    def run_cycle(self):
        """Run a single scheduling cycle"""
        task = self._get_next_task()
        if not task:
            # No ready tasks, sleep for a bit
            time.sleep(self.time_quantum_ms / 1000)
            return
            
        # Update task status
        task.status = TaskStatus.RUNNING
        self.current_task = task
        
        # Execute the task and measure time
        start_time = time.time() * 1000
        try:
            task.function(*task.args, **(task.kwargs or {}))
        except Exception as e:
            print(f"Error executing task {task.id}: {e}")
            # Could report to fault monitor here
        finally:
            execution_time = time.time() * 1000 - start_time
            
            # Update task metrics
            self._update_task_metrics(task, execution_time)
            
            # If periodic, schedule next execution
            if task.period_ms > 0:
                task.next_release_time = max(
                    task.next_release_time + task.period_ms,
                    time.time() * 1000  # Don't schedule in the past
                )
                task.status = TaskStatus.READY
            else:
                # Aperiodic task is done
                task.status = TaskStatus.TERMINATED
                
            self.current_task = None
        
    def run(self):
        """Run the scheduler until stopped"""
        self.stop_event.clear()
        while not self.stop_event.is_set():
            self.run_cycle()
        
    def stop(self):
        """Stop the scheduler"""
        self.stop_event.set()


class AdvancedProcessManager:
    """Advanced process management system for ADAS simulation"""
    def __init__(self, config: Dict):
        self.config = config
        self.scheduler = RTScheduler(
            policy=SchedulingPolicy.FIXED_PRIORITY,
            time_quantum_ms=config.get('scheduler', {}).get('time_quantum_ms', 10)
        )
        self.resource_manager = ResourceManager()
        self.message_broker = MessageBroker()
        self.fault_monitor = FaultMonitor(self.message_broker)
        
        # Set up fault monitor
        self.scheduler.set_fault_monitor(self.fault_monitor)
        
        # Set up key queues
        self.message_broker.register_queue("system")
        self.message_broker.register_queue("system_faults")
        self.message_broker.register_queue("sensor_data")
        self.message_broker.register_queue("perception")
        self.message_broker.register_queue("planning")
        self.message_broker.register_queue("control")
        
        # Process control
        self.scheduler_thread = None
        self.system_priority_set = False
        
    def set_system_priority(self, priority_level: str) -> bool:
        """Set process priority at OS level"""
        try:
            if platform.system() == "Windows":
                try:
                    import win32api
                    import win32process
                    import win32con
                except ImportError:
                    try:
                        import psutil
                    except ImportError:
                        print("Process priority unavailable on Windows: pywin32 and psutil not installed.")
                        return False
                    else:
                        priorities = {
                            "high": psutil.HIGH_PRIORITY_CLASS,
                            "above_normal": psutil.ABOVE_NORMAL_PRIORITY_CLASS,
                            "normal": psutil.NORMAL_PRIORITY_CLASS,
                            "below_normal": psutil.BELOW_NORMAL_PRIORITY_CLASS,
                            "idle": psutil.IDLE_PRIORITY_CLASS,
                            "realtime": psutil.REALTIME_PRIORITY_CLASS,
                        }
                        if priority_level not in priorities:
                            return False
                        psutil.Process().nice(priorities[priority_level])
                else:
                    priorities = {
                        "high": win32process.HIGH_PRIORITY_CLASS,
                        "above_normal": win32process.ABOVE_NORMAL_PRIORITY_CLASS,
                        "normal": win32process.NORMAL_PRIORITY_CLASS,
                        "below_normal": win32process.BELOW_NORMAL_PRIORITY_CLASS,
                        "idle": win32process.IDLE_PRIORITY_CLASS,
                        "realtime": win32process.REALTIME_PRIORITY_CLASS,
                    }
                    if priority_level not in priorities:
                        return False
                    handle = win32api.GetCurrentProcess()
                    win32process.SetPriorityClass(handle, priorities[priority_level])
                    
            elif platform.system() == "Linux":
                # For Linux, use nice values
                nice_values = {
                    "high": -10,
                    "above_normal": -5,
                    "normal": 0,
                    "below_normal": 5,
                    "idle": 10,
                    "realtime": -20
                }
                
                if priority_level not in nice_values:
                    return False
                    
                os.nice(nice_values[priority_level] - os.nice(0))
                
            self.system_priority_set = True
            return True
            
        except Exception as e:
            print(f"Failed to set process priority: {e}")
            return False
            
    def register_signal_handlers(self, shutdown_handler=None):
        """Register handlers for system signals"""
        def signal_handler(sig, frame):
            print(f"\nReceived signal {sig}, shutting down...")
            if shutdown_handler:
                shutdown_handler(sig, frame)
            self.stop()
            
        # Register for common signals
        signal.signal(signal.SIGINT, signal_handler)   # Ctrl+C
        signal.signal(signal.SIGTERM, signal_handler)  # Termination request
        
        # On Windows, SIGBREAK is sent when Ctrl+Break is pressed
        if platform.system() == "Windows":
            signal.signal(signal.SIGBREAK, signal_handler)
            
    def add_task(self, task_id: str, function: Callable, priority: TaskPriority, 
                 period_ms: int, deadline_ms: int, 
                 args: Tuple = (), kwargs: Dict = None) -> Task:
        """Add a task to the scheduler"""
        task = Task(
            id=task_id,
            function=function,
            priority=priority,
            period_ms=period_ms,
            deadline_ms=deadline_ms,
            args=args,
            kwargs=kwargs,
            next_release_time=time.time() * 1000
        )
        self.scheduler.add_task(task)
        return task
        
    def register_resource(self, resource_id: str, resource: Any):
        """Register a shared resource"""
        self.resource_manager.register_resource(resource_id, resource)
        
    def start(self):
        """Start the process manager"""
        if self.scheduler_thread and self.scheduler_thread.is_alive():
            return
            
        # Start scheduler in a separate thread
        self.scheduler_thread = threading.Thread(target=self.scheduler.run)
        self.scheduler_thread.daemon = True
        self.scheduler_thread.start()
        
    def stop(self):
        """Stop the process manager"""
        if self.scheduler_thread and self.scheduler_thread.is_alive():
            self.scheduler.stop()
            self.scheduler_thread.join(timeout=1.0)
            
    def get_task_metrics(self) -> Dict[str, TaskMetrics]:
        """Get performance metrics for all tasks"""
        return {task_id: task.metrics for task_id, task in self.scheduler.tasks.items()}
        
    def send_message(self, message: Message):
        """Send a message through the broker"""
        self.message_broker.send_message(message)
        
    def receive_message(self, queue_id: str, timeout: float = 0) -> Optional[Message]:
        """Receive a message from a queue"""
        return self.message_broker.receive_message(queue_id, timeout)
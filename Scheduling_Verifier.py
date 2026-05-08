#Scheduling Verifier 
import time
import threading
from typing import Dict, Any, List, Set, Tuple, Optional
from process_manager import TaskPriority, TaskStatus, Task

class SchedulingVerifier:
    """
    Implements basic formal verification for real-time scheduling properties
    using runtime monitoring of temporal logic properties.
    """
    def __init__(self):
        self.active_properties = []
        self.violations = []
        self.verification_active = False
        self.verification_thread = None
        self.stop_event = threading.Event()
        
    def add_property(self, property_name: str, check_function, severity: int = 1):
        """Add a temporal property to verify"""
        self.active_properties.append({
            'name': property_name,
            'check': check_function,
            'severity': severity,  # 1-5, with 5 being most severe
            'violations': 0
        })
        
    def start_verification(self, check_interval_ms: int = 100):
        """Start verification process in a separate thread"""
        if self.verification_active:
            return
            
        self.verification_active = True
        self.stop_event.clear()
        
        def verification_loop():
            while not self.stop_event.is_set():
                self.check_all_properties()
                time.sleep(check_interval_ms / 1000)
                
        self.verification_thread = threading.Thread(target=verification_loop)
        self.verification_thread.daemon = True
        self.verification_thread.start()
        
    def stop_verification(self):
        """Stop the verification process"""
        if not self.verification_active:
            return
            
        self.stop_event.set()
        if self.verification_thread:
            self.verification_thread.join(timeout=1.0)
            
        self.verification_active = False
        
    def check_all_properties(self):
        """Check all registered properties"""
        for prop in self.active_properties:
            try:
                result = prop['check']()
                if not result:
                    # Property violated
                    prop['violations'] += 1
                    self.violations.append({
                        'property': prop['name'],
                        'timestamp': time.time(),
                        'severity': prop['severity']
                    })
            except Exception as e:
                print(f"Error checking property {prop['name']}: {e}")
                
    def get_report(self) -> Dict:
        """Get verification report"""
        return {
            'active_properties': len(self.active_properties),
            'total_violations': len(self.violations),
            'violations_by_property': {
                prop['name']: prop['violations'] for prop in self.active_properties
            },
            'recent_violations': self.violations[-10:] if self.violations else []
        }


class ResourceDeadlockDetector:
    """
    Implements deadlock detection for resource management.
    """
    def __init__(self):
        self.resource_allocation = {}  # resource_id -> task_id
        self.resource_waiting = {}     # resource_id -> [task_ids]
        self.task_resources = {}       # task_id -> [resource_ids]
        
    def resource_requested(self, task_id: str, resource_id: str):
        """Register that a task is requesting a resource"""
        if resource_id not in self.resource_waiting:
            self.resource_waiting[resource_id] = []
            
        self.resource_waiting[resource_id].append(task_id)
        
    def resource_acquired(self, task_id: str, resource_id: str):
        """Register that a task has acquired a resource"""
        self.resource_allocation[resource_id] = task_id
        
        # Remove from waiting list
        if resource_id in self.resource_waiting and task_id in self.resource_waiting[resource_id]:
            self.resource_waiting[resource_id].remove(task_id)
            
        # Update task resources
        if task_id not in self.task_resources:
            self.task_resources[task_id] = []
            
        self.task_resources[task_id].append(resource_id)
        
    def resource_released(self, task_id: str, resource_id: str):
        """Register that a task has released a resource"""
        if resource_id in self.resource_allocation:
            del self.resource_allocation[resource_id]
            
        # Update task resources
        if task_id in self.task_resources and resource_id in self.task_resources[task_id]:
            self.task_resources[task_id].remove(resource_id)
            
    def check_deadlocks(self) -> List[Dict]:
        """
        Check for deadlocks using resource allocation graph.
        Uses cycle detection to identify potential deadlocks.
        
        Returns:
            List of deadlock descriptions if found
        """
        # Build wait-for graph
        wait_for = {}  # task_id -> set(task_ids)
        
        for resource_id, waiting_tasks in self.resource_waiting.items():
            if resource_id in self.resource_allocation:
                holder = self.resource_allocation[resource_id]
                
                for waiter in waiting_tasks:
                    if waiter not in wait_for:
                        wait_for[waiter] = set()
                        
                    wait_for[waiter].add(holder)
                    
        # Check for cycles in wait-for graph using DFS
        visited = set()
        recursion_stack = set()
        deadlocks = []
        
        def dfs(task_id, path):
            visited.add(task_id)
            recursion_stack.add(task_id)
            
            if task_id in wait_for:
                for neighbor in wait_for[task_id]:
                    if neighbor not in visited:
                        result = dfs(neighbor, path + [neighbor])
                        if result:
                            return result
                    elif neighbor in recursion_stack:
                        # Found a cycle (deadlock)
                        cycle_start = path.index(neighbor)
                        deadlock_tasks = path[cycle_start:] + [neighbor]
                        
                        # Find involved resources
                        resources = []
                        for i in range(len(deadlock_tasks) - 1):
                            t1, t2 = deadlock_tasks[i], deadlock_tasks[i + 1]
                            # Find resources t1 holds that t2 waits for
                            for r in self.task_resources.get(t1, []):
                                if r in self.resource_waiting and t2 in self.resource_waiting[r]:
                                    resources.append(r)
                                    
                        return {
                            'tasks': deadlock_tasks,
                            'resources': resources
                        }
                        
            recursion_stack.remove(task_id)
            return None
        
        for task_id in wait_for:
            if task_id not in visited:
                result = dfs(task_id, [task_id])
                if result:
                    deadlocks.append(result)
                    
        return deadlocks


class SafetyPropertyMonitor:
    """
    Runtime verification for critical safety properties.
    """
    def __init__(self):
        self.properties = {}
        self.active = True
        self.violation_count = 0
        self.last_violations = []
        
    def register_property(self, name: str, condition_func, severity: int = 1,
                        action_on_violation=None):
        """Register a safety property to monitor"""
        self.properties[name] = {
            'condition': condition_func,
            'severity': severity,
            'action': action_on_violation,
            'violations': 0
        }
        
    def check_properties(self, context: Dict):
        """
        Check all registered properties against current context.
        
        Args:
            context: Dictionary with current system state
        """
        if not self.active:
            return
            
        for name, prop in self.properties.items():
            try:
                # Check if property is satisfied
                satisfied = prop['condition'](context)
                
                if not satisfied:
                    # Property violated
                    prop['violations'] += 1
                    self.violation_count += 1
                    
                    violation = {
                        'property': name,
                        'timestamp': time.time(),
                        'severity': prop['severity'],
                        'context': context.copy()  # Copy of context at violation time
                    }
                    
                    self.last_violations.append(violation)
                    if len(self.last_violations) > 10:
                        self.last_violations.pop(0)
                        
                    # Execute violation action if provided
                    if prop['action']:
                        prop['action'](violation)
                        
            except Exception as e:
                print(f"Error checking property {name}: {e}")
                
    def get_safety_report(self) -> Dict:
        """Get safety monitoring report"""
        return {
            'active_properties': len(self.properties),
            'total_violations': self.violation_count,
            'property_status': {
                name: {
                    'violations': prop['violations'],
                    'severity': prop['severity']
                }
                for name, prop in self.properties.items()
            },
            'recent_violations': self.last_violations
        }


# Example usage with the ADAS system
def setup_formal_verification(adas_system):
    """Set up formal verification for an ADAS system"""
    # Create verifiers
    scheduling_verifier = SchedulingVerifier()
    deadlock_detector = ResourceDeadlockDetector()
    safety_monitor = SafetyPropertyMonitor()
    
    # Register scheduling properties
    scheduling_verifier.add_property(
        "no_critical_task_preemption",
        lambda: not any(task.priority.value > TaskPriority.CRITICAL.value 
                     and task.status == TaskStatus.RUNNING
                     for task in adas_system.process_manager.scheduler.tasks.values()),
        severity=5
    )
    
    scheduling_verifier.add_property(
        "control_deadline_always_met",
        lambda: not any(task.id == "control" and task.metrics.deadline_misses > 0
                     for task in adas_system.process_manager.scheduler.tasks.values()),
        severity=4
    )
    
    # Register safety properties
    def emergency_brake_condition(context):
        """Check that emergency brake is activated when obstacle is too close"""
        vehicle = context.get('vehicle')
        obstacle_distance = context.get('obstacle_distance', float('inf'))
        
        if vehicle and obstacle_distance < vehicle.config.get('emergency_brake_distance', 5):
            # Should be braking
            return vehicle.brake_status
        return True
    
    safety_monitor.register_property(
        "emergency_brake_activation",
        emergency_brake_condition,
        severity=5,
        action_on_violation=lambda v: adas_system.activate_failsafe_mode()
    )
    
    def lane_departure_prevention(context):
        """Check that steering corrects lane departure"""
        vehicle = context.get('vehicle')
        
        if vehicle and abs(vehicle.lane_offset) > 2.0:
            # Check if steering is in the correct direction
            if vehicle.lane_offset > 0 and vehicle.steering_angle >= 0:
                return False
            if vehicle.lane_offset < 0 and vehicle.steering_angle <= 0:
                return False
        return True
    
    safety_monitor.register_property(
        "lane_departure_prevention",
        lane_departure_prevention,
        severity=3
    )
    
    # Start verification
    scheduling_verifier.start_verification()
    
    # Monkey patch resource manager to track resource usage
    original_acquire = adas_system.process_manager.resource_manager.acquire
    original_release = adas_system.process_manager.resource_manager.release
    
    def acquire_with_tracking(resource_id, timeout=None):
        task_id = adas_system.process_manager.scheduler.current_task.id if adas_system.process_manager.scheduler.current_task else "unknown"
        deadlock_detector.resource_requested(task_id, resource_id)
        result = original_acquire(resource_id, timeout)
        if result:
            deadlock_detector.resource_acquired(task_id, resource_id)
        return result
    
    def release_with_tracking(resource_id):
        task_id = adas_system.process_manager.scheduler.current_task.id if adas_system.process_manager.scheduler.current_task else "unknown"
        deadlock_detector.resource_released(task_id, resource_id)
        return original_release(resource_id)
    
    adas_system.process_manager.resource_manager.acquire = acquire_with_tracking
    adas_system.process_manager.resource_manager.release = release_with_tracking
    
    # Add safety checking to control task
    original_control_task = adas_system.control_task
    
    def control_task_with_safety():
        # Collect context for safety checks
        context = {
            'vehicle': adas_system.vehicle,
            'obstacle_distance': adas_system.obstacle_distance,
            'timestamp': time.time()
        }
        
        # Check safety properties
        safety_monitor.check_properties(context)
        
        # Run original control task
        return original_control_task()
    
    adas_system.control_task = control_task_with_safety
    
    # Add periodic deadlock checking
    original_monitoring_task = adas_system.monitoring_task
    
    def monitoring_task_with_verification():
        # Check for deadlocks
        deadlocks = deadlock_detector.check_deadlocks()
        if deadlocks:
            print(f"⚠️ Potential deadlock detected: {deadlocks}")
            
        # Get verification reports
        scheduling_report = scheduling_verifier.get_report()
        safety_report = safety_monitor.get_safety_report()
        
        # Log verification status
        if scheduling_report['total_violations'] > 0 or safety_report['total_violations'] > 0:
            adas_system.logger.log(
                f"Formal verification violations: {scheduling_report['total_violations']} scheduling, "
                f"{safety_report['total_violations']} safety", 
                "warning"
            )
        
        # Run original monitoring task
        return original_monitoring_task()
    
    adas_system.monitoring_task = monitoring_task_with_verification
    
    return {
        'scheduling_verifier': scheduling_verifier,
        'deadlock_detector': deadlock_detector,
        'safety_monitor': safety_monitor
    }
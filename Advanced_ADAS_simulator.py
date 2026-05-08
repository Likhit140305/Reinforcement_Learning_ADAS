# Advanced ADAS Simulation
import time
import threading
from typing import Dict, Any
from config import SIMULATION_CONFIG, SYSTEM_CONFIG
from Scenario_generator import ScenarioGenerator
from sensor_camera import CameraSimulator
from sensor_lidar import LidarSimulator
from sensor_radar import RadarSimulator
from Vehicle_State import VehicleState
from planning_module import PathPlanner
from controller import VehicleController
# Import our new advanced components
from process_manager import (
    AdvancedProcessManager, TaskPriority, Message, MessageType, 
    FaultMonitor, FaultType, FaultEvent
)
from perception_processor import AsyncPerceptionProcessor
from rl_agent import LightweightRLAgent


class AdvancedADASSystem:
    """
    Advanced ADAS system integrating real-time process management
    and sophisticated perception processing
    """
    def __init__(self, config: Dict):
        self.config = config
        
        # Initialize vehicle state
        self.vehicle = VehicleState()
        self.vehicle.speed = config.get('default_speed', 50)
        
        # Initialize process manager
        self.process_manager = AdvancedProcessManager(config)
        
        # Initialize regular components
        self.camera = CameraSimulator(config)
        self.lidar = LidarSimulator(config)
        self.radar = RadarSimulator(config)
        self.planner = PathPlanner(config)
        self.controller = VehicleController(config)
        self.scenario = ScenarioGenerator(config)
        
        # Initialize advanced perception processor
        self.perception = AsyncPerceptionProcessor(config, self.process_manager)
        
        # Set up shared resources
        self.process_manager.register_resource("vehicle_state", self.vehicle)
        self.process_manager.register_resource("scenario", self.scenario)
        
        # Set up fault handlers
        self.setup_fault_handlers()
        
        # Initialize simulation state
        self.running = False
        self.obstacle_distance = float('inf')
        self.current_lane = 1
        self.last_position = 0.0
        self.cycle_count = 0
        
        # RL state caching for update step
        self.rl_agent = LightweightRLAgent()
        self.last_rl_state = None
        self.last_rl_action = None
        
        # Configure real-time tasks
        self.configure_tasks()
        
    def configure_tasks(self):
        """Configure real-time tasks with appropriate priorities and deadlines"""
        # 1. Sensor data acquisition task (highest priority)
        self.process_manager.add_task(
            task_id="sensor_acquisition",
            function=self.sensor_acquisition_task,
            priority=TaskPriority.CRITICAL,
            period_ms=100,  # 10Hz
            deadline_ms=50,  # Must complete within 50ms
            args=()
        )
        
        # 2. Perception processing task
        self.process_manager.add_task(
            task_id="perception_processing",
            function=self.perception_task,
            priority=TaskPriority.HIGH,
            period_ms=100,  # 10Hz
            deadline_ms=80,  # Must complete within 80ms
            args=()
        )
        
        # 3. Planning task
        self.process_manager.add_task(
            task_id="planning",
            function=self.planning_task,
            priority=TaskPriority.NORMAL,
            period_ms=100,  # 10Hz
            deadline_ms=30,  # Must complete within 30ms
            args=()
        )
        
        # 4. Control task
        self.process_manager.add_task(
            task_id="control",
            function=self.control_task,
            priority=TaskPriority.HIGH,
            period_ms=50,  # 20Hz (faster than perception)
            deadline_ms=20,  # Must complete within 20ms
            args=()
        )
        
        # 5. Scenario update task
        self.process_manager.add_task(
            task_id="scenario_update",
            function=self.scenario_update_task,
            priority=TaskPriority.NORMAL,
            period_ms=100,  # 10Hz
            deadline_ms=50,  # Must complete within 50ms
            args=()
        )
        
        # 6. Monitoring task (lowest priority)
        self.process_manager.add_task(
            task_id="system_monitoring",
            function=self.monitoring_task,
            priority=TaskPriority.LOW,
            period_ms=1000,  # 1Hz
            deadline_ms=500,  # Not time-critical
            args=()
        )
    
    def setup_fault_handlers(self):
        """Set up handlers for different types of faults"""
        # Register deadline miss handler
        self.process_manager.fault_monitor.register_handler(
            FaultType.DEADLINE_MISS,
            self.handle_deadline_miss
        )
        
        # Register execution error handler
        self.process_manager.fault_monitor.register_handler(
            FaultType.EXECUTION_ERROR,
            self.handle_execution_error
        )
    
    def handle_deadline_miss(self, fault: FaultEvent):
        """Handle deadline miss events"""
        print(f"⚠️ Deadline miss in {fault.source}: {fault.details.get('overrun', 0):.2f}ms over deadline")
        
        # For critical tasks, we might need to take action
        if fault.source == "sensor_acquisition" or fault.source == "control":
            if fault.severity >= 4:  # Very severe deadline miss
                print("🚨 Critical deadline miss! Taking corrective action...")
                # Example: Reduce speed to give more time for processing
                with self.process_manager.resource_manager as rm:
                    vehicle = rm.get_resource("vehicle_state")
                    if vehicle.speed > 20:
                        vehicle.speed *= 0.8  # Reduce speed by 20%
    
    def handle_execution_error(self, fault: FaultEvent):
        """Handle execution errors in tasks"""
        print(f"❌ Execution error in {fault.source}: {fault.details.get('error', 'Unknown error')}")
        
        # Log the error and potentially switch to fallback mode
        if fault.severity >= 3:  # Severe error
            print("🚨 Switching to failsafe mode")
            # Example: Switch to failsafe mode
            self.activate_failsafe_mode()
    
    def activate_failsafe_mode(self):
        """Activate failsafe mode when errors occur"""
        # Example actions: reduce speed, increase following distance, disable lane changes
        with self.process_manager.resource_manager as rm:
            vehicle = rm.get_resource("vehicle_state")
            vehicle.speed = min(vehicle.speed, 30)  # Cap speed at 30 km/h
    
    # === Task implementations ===
    
    def sensor_acquisition_task(self):
        """Task for sensor data acquisition"""
        try:
            # Read sensor data
            camera_data = self.camera.capture(
                lane_offset=self.vehicle.lane_offset,
                road_curvature=self.scenario.get_road_curvature(self.scenario.get_current_segment()),
                obstacle_distance=self.obstacle_distance
            )

            lidar_data = self.lidar.scan(
                closest_object=max(0, self.obstacle_distance)
            )

            radar_data = self.radar.sense(
                relative_speed=-self.vehicle.speed * 0.8
            )
            
            # Create sensor data package
            sensor_data = {
                'camera': camera_data,
                'lidar': lidar_data,
                'radar': radar_data,
                'vehicle_state': {
                    'speed': self.vehicle.speed,
                    'position': self.vehicle.position,
                    'lane_offset': self.vehicle.lane_offset,
                    'timestamp': time.time()
                }
            }
            
            # Send to perception via message broker
            message = Message(
                type=MessageType.DATA,
                sender="sensors",
                receiver="sensor_data",  # This is the queue name
                content=sensor_data
            )
            self.process_manager.message_broker.send_message(message)
            
        except Exception as e:
            print(f"Error in sensor acquisition: {e}")
            # Report fault
            fault = FaultEvent(
                type=FaultType.EXECUTION_ERROR,
                source="sensor_acquisition",
                timestamp=time.time(),
                details={"error": str(e)},
                severity=3
            )
            self.process_manager.fault_monitor.report_fault(fault)
    
    def perception_task(self):
        """Task for perception processing"""
        # The AsyncPerceptionProcessor handles this on its own
        self.perception.run_cycle()
    
    def planning_task(self):
        """Task for path planning"""
        try:
            # Check for perception output
            message = self.process_manager.message_broker.receive_message("planning", timeout=0)
            if message and message.type == MessageType.DATA:
                import json
                perception_output = message.content
                
                # Generate plan based on perception
                with self.process_manager.resource_manager as rm:
                    vehicle_state = rm.get_resource("vehicle_state")
                    
                    # 1. State Extraction for RL
                    threat_level, threat_details = self.planner._evaluate_threat_level(perception_output)
                    collision_risk_flag = 'collision_risk' in threat_details
                    lane_departure_flag = 'lane_departure' in threat_details
                    
                    # Find min front distance from perception objects
                    min_dist = float('inf')
                    if hasattr(perception_output, 'objects'):
                        for obj in perception_output.objects:
                            if hasattr(obj, 'distance') and hasattr(obj, 'lateral_offset'):
                                if abs(obj.lateral_offset - vehicle_state.lane_offset) < 2.0:
                                    min_dist = min(min_dist, obj.distance)
                    if min_dist == float('inf'):
                        min_dist = self.obstacle_distance # fallback
                    
                    current_rl_state = [
                        vehicle_state.speed, 
                        min_dist, 
                        collision_risk_flag, 
                        lane_departure_flag, 
                        vehicle_state.lane_offset
                    ]
                    
                    # 2. Get RL Action and Confidence
                    rl_action, confidence = self.rl_agent.get_action(current_rl_state)
                    
                    # 3. Plan with Confidence Gating
                    CONFIDENCE_THRESHOLD = 0.6
                    if confidence < CONFIDENCE_THRESHOLD:
                        plan = self.planner.plan(perception_output, vehicle_state)
                        safety_overrides = ["RL bypassed: Low confidence"]
                    else:
                        plan, safety_overrides = self.planner.plan_with_rl(perception_output, vehicle_state, rl_action)
                    
                    # 4. Update RL Agent policy if we have a previous state
                    if self.last_rl_state is not None:
                        reward = self.rl_agent.calculate_reward(
                            current_action=self.last_rl_action,
                            safety_overrides=safety_overrides,
                            final_action=plan.action
                        )
                        self.rl_agent.update(
                            state=self.last_rl_state,
                            action=self.last_rl_action,
                            reward=reward,
                            next_state=current_rl_state
                        )
                        
                    # Save current state for next cycle
                    self.last_rl_state = current_rl_state
                    self.last_rl_action = rl_action

                    # 5. Structured JSON Logging
                    log_data = {
                        "state": {
                            "speed": round(current_rl_state[0], 2),
                            "front_distance": round(current_rl_state[1], 2),
                            "collision_risk": current_rl_state[2],
                            "lane_departure": current_rl_state[3],
                            "lane_offset": round(current_rl_state[4], 2)
                        },
                        "rl_action": rl_action,
                        "confidence": round(confidence, 2),
                        "final_action": plan.action,
                        "overrides": safety_overrides
                    }
                    
                    print(f"\n[RL Event] {json.dumps(log_data)}")

                    # Send plan to control
                    plan_message = Message(
                        type=MessageType.DATA,
                        sender="planning",
                        receiver="control",
                        content=plan
                    )
                    self.process_manager.message_broker.send_message(plan_message)
                    
        except Exception as e:
            print(f"Error in planning: {e}")
            fault = FaultEvent(
                type=FaultType.EXECUTION_ERROR,
                source="planning",
                timestamp=time.time(),
                details={"error": str(e)},
                severity=3
            )
            self.process_manager.fault_monitor.report_fault(fault)
    
    def control_task(self):
        """Task for vehicle control"""
        try:
            # Check for plan
            message = self.process_manager.message_broker.receive_message("control", timeout=0)
            if message and message.type == MessageType.DATA:
                plan = message.content
                
                # Generate control commands
                control = self.controller.execute(plan)
                
                # Apply control to vehicle
                with self.process_manager.resource_manager as rm:
                    vehicle = rm.get_resource("vehicle_state")
                    vehicle.update(control)
                    
                    # Update vehicle physics
                    elapsed_time = 0.05  # 50ms cycle time
                    
                    # Calculate speed change based on throttle and brake
                    accel_rate = self.config.get('acceleration_rate', 10)  # km/h per second
                    decel_rate = self.config.get('deceleration_rate', 20)  # km/h per second
                    
                    speed_change = (control.throttle * accel_rate - control.brake * decel_rate) * elapsed_time
                    max_speed = self.config.get('max_speed', 120)
                    
                    # Update speed with limits
                    vehicle.speed = max(0, min(max_speed, vehicle.speed + speed_change))
                    
                    # Update position
                    position_change = vehicle.speed / 3.6 * elapsed_time  # km/h to m/s
                    vehicle.position += position_change
                    
                    # Update obstacle distance if present
                    if self.obstacle_distance != float('inf'):
                        self.obstacle_distance -= position_change
                    
                    # Print basic status
                    if self.cycle_count % 20 == 0:  # Every 20 cycles (1 second)
                        print(f"Speed: {vehicle.speed:.1f} km/h | Position: {vehicle.position:.1f}m | "
                              f"Throttle: {control.throttle:.2f} | Brake: {control.brake:.2f}")
                        
                    self.cycle_count += 1
                    
        except Exception as e:
            print(f"Error in control: {e}")
            fault = FaultEvent(
                type=FaultType.EXECUTION_ERROR,
                source="control",
                timestamp=time.time(),
                details={"error": str(e)},
                severity=4  # High severity for control errors
            )
            self.process_manager.fault_monitor.report_fault(fault)
    
    def scenario_update_task(self):
        """Task for updating the driving scenario"""
        try:
            with self.process_manager.resource_manager as rm:
                vehicle = rm.get_resource("vehicle_state")
                scenario = rm.get_resource("scenario")
                
                # Update the scenario based on vehicle position
                current_segment = scenario.update_position(vehicle.position, self.last_position)
                self.last_position = vehicle.position
                
                # Update lane targets
                current_lane_offset, target_lane_offset = scenario.get_lane_targets(
                    current_segment, self.current_lane
                )
                
                # Gradually move toward target lane
                lane_change_speed = 0.2  # meters per cycle
                if abs(vehicle.lane_offset - target_lane_offset) > 0.1:
                    if vehicle.lane_offset < target_lane_offset:
                        vehicle.lane_offset += min(lane_change_speed, target_lane_offset - vehicle.lane_offset)
                    else:
                        vehicle.lane_offset -= min(lane_change_speed, vehicle.lane_offset - target_lane_offset)
                        
                    # Update current lane if we've completed a lane change
                    lane_width = self.config.get('lane_width', 3.5)
                    self.current_lane = round((vehicle.lane_offset + (current_segment['lanes'] - 1) * lane_width / 2) / lane_width)
                    self.current_lane = max(0, min(current_segment['lanes'] - 1, self.current_lane))
                
                # Get information about nearby vehicles
                nearby_vehicles = scenario.get_nearby_vehicles(
                    current_segment, vehicle.position, self.current_lane
                )
                
                # Update obstacle distance based on vehicles in front
                if nearby_vehicles['front']['distance'] < float('inf'):
                    self.obstacle_distance = nearby_vehicles['front']['distance']
                
        except Exception as e:
            print(f"Error in scenario update: {e}")
            fault = FaultEvent(
                type=FaultType.EXECUTION_ERROR,
                source="scenario_update",
                timestamp=time.time(),
                details={"error": str(e)},
                severity=2
            )
            self.process_manager.fault_monitor.report_fault(fault)
    
    def monitoring_task(self):
        """Task for system monitoring and performance tracking"""
        try:
            # Get task metrics
            task_metrics = self.process_manager.get_task_metrics()
            
            # Get perception metrics
            perception_metrics = self.perception.get_metrics()
            
            # Print performance summary
            print("\n===== System Performance =====")
            print(f"Cycle count: {self.cycle_count}")
            
            print("\nTask Execution Times (ms):")
            for task_id, metrics in task_metrics.items():
                deadline_miss_rate = metrics.deadline_misses / max(1, metrics.total_executions)
                print(f"  {task_id}: avg={metrics.avg_execution_time:.2f}, "
                      f"max={metrics.max_execution_time:.2f}, "
                      f"miss_rate={deadline_miss_rate:.2%}")
            
            print("\nPerception Performance:")
            print(f"  Avg processing time: {perception_metrics.get('avg_processing_time', 0):.2f}ms")
            print(f"  Frames processed: {perception_metrics.get('frame_count', 0)}")
            
            print("=============================\n")
        
        except Exception as e:
            print(f"Error in monitoring: {e}")
    
    def run(self, duration_seconds=30):
        """Run the advanced ADAS simulation"""
        # Set high priority for the process
        self.process_manager.set_system_priority("high")
        
        # Register signal handlers
        self.process_manager.register_signal_handlers()
        
        # Start the process manager
        self.process_manager.start()
        
        print("Starting Advanced ADAS Simulation with Real-time Process Management")
        print("------------------------------------------------------------------")
        
        # Run for specified duration
        self.running = True
        start_time = time.time()
        
        try:
            while self.running and (time.time() - start_time < duration_seconds):
                # The real work is done by the scheduled tasks
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            print("\nSimulation interrupted by user")
        finally:
            self.running = False
            self.process_manager.stop()
            
            # Print summary
            print("\nSimulation completed")
            print(f"--------------------------------------------------")
            print(f"Cycles: {self.cycle_count}")
            print(f"Final position: {self.vehicle.position:.1f}m")
            print(f"Final speed: {self.vehicle.speed:.1f}km/h")
            print(f"Average speed: {self.vehicle.position / max(0.1, (time.time() - start_time)) * 3.6:.1f}km/h")
            print(f"--------------------------------------------------")


# Example fault injection for testing
class FaultInjector:
    def __init__(self, adas_system):
        self.adas_system = adas_system
        
    def inject_deadline_miss(self, task_id="perception_processing"):
        """Inject a deadline miss fault by causing a task to take too long"""
        # Find the task
        if task_id in self.adas_system.process_manager.scheduler.tasks:
            task = self.adas_system.process_manager.scheduler.tasks[task_id]
            
            # Create a fault manually
            fault = FaultEvent(
                type=FaultType.DEADLINE_MISS,
                source=task_id,
                timestamp=time.time(),
                details={
                    "deadline": task.deadline_ms,
                    "execution_time": task.deadline_ms * 1.5,
                    "overrun": task.deadline_ms * 0.5
                },
                severity=3
            )
            
            # Report the fault
            self.adas_system.process_manager.fault_monitor.report_fault(fault)
            print(f"Injected deadline miss fault for task {task_id}")
            
    def inject_execution_error(self, task_id="sensor_acquisition"):
        """Inject an execution error fault"""
        fault = FaultEvent(
            type=FaultType.EXECUTION_ERROR,
            source=task_id,
            timestamp=time.time(),
            details={"error": "Simulated error for testing"},
            severity=4
        )
        
        # Report the fault
        self.adas_system.process_manager.fault_monitor.report_fault(fault)
        print(f"Injected execution error fault for task {task_id}")


def main():
    """Main entry point for the advanced ADAS simulation"""
    # Combine configuration
    config = {**SIMULATION_CONFIG, **SYSTEM_CONFIG}
    
    # Override for testing
    config['simulation_duration'] = 30.0
    
    # Create and run the ADAS system
    adas_system = AdvancedADASSystem(config)
    
    # Optional: Create a fault injector for testing
    fault_injector = FaultInjector(adas_system)
    
    # Start a background thread to inject faults after 10 seconds
    def inject_faults():
        time.sleep(10)
        fault_injector.inject_deadline_miss()
        time.sleep(5)
        fault_injector.inject_execution_error()
    
    # Uncomment to enable fault injection
    # fault_thread = threading.Thread(target=inject_faults)
    # fault_thread.daemon = True
    # fault_thread.start()
    
    # Run the simulation
    adas_system.run(duration_seconds=30)


if __name__ == "__main__":
    main()

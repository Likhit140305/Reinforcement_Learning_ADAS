# integrated_adas_simulator.py
import time
import random
import multiprocessing as mp
import threading
from typing import Dict, Any
from config import SIMULATION_CONFIG, SYSTEM_CONFIG
from Vehicle_State import VehicleState
from controller import VehicleController
from sensor_camera import CameraSimulator
from sensor_lidar import LidarSimulator
from sensor_radar import RadarSimulator
from planning_module import PathPlanner
from os_memorymanager import ADASLogger
from process_manager import AdvancedProcessManager
from Scenario_generator import ScenarioGenerator
from process_manager import (
    TaskPriority, Message, MessageType, 
    FaultMonitor, FaultType, FaultEvent
)
from perception_processor import AsyncPerceptionProcessor
from rl_agent import LightweightRLAgent

class IntegratedADASSimulator:
    def __init__(self, config: Dict):
        self._validate_config(config)
        self.config = config
        self.vehicle = VehicleState()
        # We'll start with a default speed but will update this based on scenario
        self.vehicle.speed = config.get('default_speed', 50)
        self.logger = ADASLogger()
        self.process_manager = AdvancedProcessManager(config)
        
        # Initialize components
        self.camera = CameraSimulator(config)
        self.lidar = LidarSimulator(config)
        self.radar = RadarSimulator(config)
        self.planner = PathPlanner(config)
        self.controller = VehicleController(config)
        self.scenario = ScenarioGenerator(config)
        self.perception = AsyncPerceptionProcessor(config, self.process_manager)
        
        # Simulation state
        self.running = False
        self.obstacle_distance = float('inf')
        self.road_curvature = 0.0
        self.current_lane = 1
        self.last_position = 0.0
        self.cycle_count = 0
        
        # RL state caching for update step
        self.rl_agent = LightweightRLAgent()
        self.last_rl_state = None
        self.last_rl_action = None
        
        # Setup resources and tasks
        self.process_manager.register_resource("vehicle_state", self.vehicle)
        self.process_manager.register_resource("scenario", self.scenario)
        self.configure_tasks()
        self.setup_fault_handlers()

        # Initialize vehicle with the speed from the current road segment
        self._update_vehicle_speed()

    def _validate_config(self, config: Dict):
        required_fields = ['default_speed', 'max_speed', 'sensor_update_rate',
                          'simulation_duration', 'safe_distance']
        missing = [field for field in required_fields if field not in config]
        if missing:
            raise ValueError(f"Missing config fields: {', '.join(missing)}")

    def _update_vehicle_speed(self):
        """Update vehicle speed based on current road segment's speed limit"""
        current_segment = self.scenario.get_current_segment()
        target_speed = self.scenario.get_target_speed(
            current_segment, obstacles_present=(self.obstacle_distance < 50)
        )
        # Only update if the current speed is significantly different from target
        if abs(self.vehicle.speed - target_speed) > 5:
            self.logger.log(f"Adjusting speed to match {current_segment['type']} - " 
                            f"Target: {target_speed} km/h", "info")
            self.vehicle.speed = target_speed

    def configure_tasks(self):
        """Configure real-time tasks with hybrid parameters"""
        base_period = int(self.config['sensor_update_rate'] * 1000)
        
        tasks = [
            ("sensor_acquisition", self.sensor_acquisition_task, TaskPriority.CRITICAL, base_period, base_period//2),
            ("perception_processing", self.perception_task, TaskPriority.HIGH, base_period, int(base_period*0.8)),
            ("planning", self.planning_task, TaskPriority.NORMAL, base_period, int(base_period*0.3)),
            ("control", self.control_task, TaskPriority.HIGH, base_period//2, int(base_period*0.2)),
            ("scenario_update", self.scenario_update_task, TaskPriority.NORMAL, base_period, base_period//2),
            ("system_monitoring", self.monitoring_task, TaskPriority.LOW, 1000, 500)
        ]
        
        for task_id, func, prio, period, deadline in tasks:
            self.process_manager.add_task(
                task_id=task_id,
                function=func,
                priority=prio,
                period_ms=period,
                deadline_ms=deadline,
                args=()
            )

    def setup_fault_handlers(self):
        self.process_manager.fault_monitor.register_handler(
            FaultType.DEADLINE_MISS, self.handle_deadline_miss)
        self.process_manager.fault_monitor.register_handler(
            FaultType.EXECUTION_ERROR, self.handle_execution_error)

    def handle_deadline_miss(self, fault: FaultEvent):
        self.logger.log(f"Deadline miss in {fault.source}: {fault.details.get('overrun',0):.2f}ms", "warning")
        if fault.severity >= 4 and fault.source in ["sensor_acquisition", "control"]:
            with self.process_manager.resource_manager as rm:
                vehicle = rm.get_resource("vehicle_state")
                vehicle.speed *= 0.8

    def handle_execution_error(self, fault: FaultEvent):
        self.logger.log(f"Execution error in {fault.source}: {fault.details.get('error','')}", "error")
        if fault.severity >= 3:
            self.activate_failsafe_mode()

    def activate_failsafe_mode(self):
        with self.process_manager.resource_manager as rm:
            vehicle = rm.get_resource("vehicle_state")
            vehicle.speed = min(vehicle.speed, 30)
        self.logger.log("Failsafe activated: Speed capped at 30 km/h", "critical")

    def sensor_acquisition_task(self):
        try:
            sensor_data = {
                'camera': self.camera.capture(
                    self.vehicle.lane_offset,
                    self.scenario.get_road_curvature(self.scenario.get_current_segment()),
                    self.obstacle_distance
                ),
                'lidar': self.lidar.scan(max(0, self.obstacle_distance)),
                'radar': self.radar.sense(-self.vehicle.speed * 0.8),
                'vehicle_state': {
                    'speed': self.vehicle.speed,
                    'position': self.vehicle.position,
                    'lane_offset': self.vehicle.lane_offset,
                    'timestamp': time.time()
                }
            }
            self.process_manager.message_broker.send_message(Message(
                MessageType.DATA, "sensors", "sensor_data", sensor_data
            ))
        except Exception as e:
            self.logger.log(f"Sensor error: {str(e)}", "error")
            self.process_manager.fault_monitor.report_fault(FaultEvent(
                FaultType.EXECUTION_ERROR, "sensor_acquisition", time.time(),
                {"error": str(e)}, 3
            ))

    def perception_task(self):
        self.perception.run_cycle()

    def planning_task(self):
        try:
            if (msg := self.process_manager.message_broker.receive_message("planning", 0)):
                import json
                with self.process_manager.resource_manager as rm:
                    vehicle_state = rm.get_resource("vehicle_state")
                    perception_output = msg.content
                    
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
                    log_json = json.dumps(log_data)
                    
                    # Separate console output for RL
                    print(f"\n[RL Event] {log_json}")
                    # Standard ADASLogger log
                    self.logger.log(log_json, "info")
                    
                    # Get current segment and target speed
                    current_segment = self.scenario.get_current_segment()
                    target_speed = self.scenario.get_target_speed(
                        current_segment, 
                        obstacles_present=(self.obstacle_distance < 50)
                    )
                    
                    # Apply target speed from scenario
                    plan.suggested_speed = target_speed
                    
                    # Send plan to control
                    self.process_manager.message_broker.send_message(Message(
                        MessageType.DATA, "planning", "control", plan
                    ))
        except Exception as e:
            self.logger.log(f"Planning error: {str(e)}", "error")
            self.process_manager.fault_monitor.report_fault(FaultEvent(
                FaultType.EXECUTION_ERROR, "planning", time.time(),
                {"error": str(e)}, 3
            ))

    def control_task(self):
        try:
            if (msg := self.process_manager.message_broker.receive_message("control", 0)):
                control = self.controller.execute(msg.content)
                with self.process_manager.resource_manager as rm:
                    vehicle = rm.get_resource("vehicle_state")
                    vehicle.update(control)
                    
                    elapsed_time = self.config['sensor_update_rate'] * 0.5
                    accel = control.throttle * self.config.get('acceleration_rate', 10)
                    decel = control.brake * self.config.get('deceleration_rate', 20)
                    
                    vehicle.speed = max(0, min(
                        self.config['max_speed'],
                        vehicle.speed + (accel - decel) * elapsed_time
                    ))
                    position_change = vehicle.speed / 3.6 * elapsed_time
                    vehicle.position += position_change
                    
                    if self.obstacle_distance < float('inf'):
                        self.obstacle_distance -= position_change
                    
                    if self.cycle_count % 20 == 0:
                        self.display_status()
                    
                    self.cycle_count += 1
        except Exception as e:
            self.logger.log(f"Control error: {str(e)}", "error")
            self.process_manager.fault_monitor.report_fault(FaultEvent(
                FaultType.EXECUTION_ERROR, "control", time.time(),
                {"error": str(e)}, 4
            ))

    def scenario_update_task(self):
        try:
            with self.process_manager.resource_manager as rm:
                vehicle = rm.get_resource("vehicle_state")
                scenario = rm.get_resource("scenario")
                
                current_segment = scenario.update_position(vehicle.position, self.last_position)
                self.last_position = vehicle.position
                
                # Update the vehicle speed based on road type when entering a new segment
                if hasattr(self, 'previous_segment_idx') and self.previous_segment_idx != scenario.current_segment_idx:
                    self.logger.log(f"Entered new road segment: {current_segment['type']} with speed limit {current_segment['speed_limit']} km/h", "info")
                    # Update vehicle target speed based on new segment
                    self._update_vehicle_speed()
                
                # Store current segment index for next comparison
                self.previous_segment_idx = scenario.current_segment_idx
                
                _, target_lane = scenario.get_lane_targets(current_segment, self.current_lane)
                lane_change_speed = 0.2
                
                if abs(vehicle.lane_offset - target_lane) > 0.1:
                    vehicle.lane_offset += min(lane_change_speed, target_lane - vehicle.lane_offset) \
                        if vehicle.lane_offset < target_lane else -min(lane_change_speed, vehicle.lane_offset - target_lane)
                    
                    lane_width = self.config.get('lane_width', 3.5)
                    self.current_lane = round((vehicle.lane_offset + (current_segment['lanes']-1)*lane_width/2)/lane_width)
                    self.current_lane = max(0, min(current_segment['lanes']-1, self.current_lane))
                
                if (front_dist := scenario.get_nearby_vehicles(
                    current_segment, vehicle.position, self.current_lane)['front']['distance']) < float('inf'):
                    self.obstacle_distance = front_dist
        except Exception as e:
            self.logger.log(f"Scenario error: {str(e)}", "error")
            self.process_manager.fault_monitor.report_fault(FaultEvent(
                FaultType.EXECUTION_ERROR, "scenario_update", time.time(),
                {"error": str(e)}, 2
            ))

    def monitoring_task(self):
        try:
            metrics = self.process_manager.get_task_metrics()
            self.logger.log("=== Performance Metrics ===", "info")
            for task_id, m in metrics.items():
                if m.total_executions:
                    miss_rate = m.deadline_misses / m.total_executions
                    self.logger.log(
                        f"{task_id}: avg={m.avg_execution_time:.2f}ms, "
                        f"max={m.max_execution_time:.2f}ms, "
                        f"miss_rate={miss_rate:.2%}", "info")
        except Exception as e:
            self.logger.log(f"Monitoring error: {str(e)}", "warning")

    def display_status(self):
        """Combined visualization from both implementations"""
        current_segment = self.scenario.get_current_segment()
        speed_limit = current_segment.get('speed_limit', 50)
        
        # Road visualization
        seg_progress = int(self.scenario.segment_progress)
        seg_length = int(current_segment['length'])
        seg_vis = '=' * int(100 * seg_progress / seg_length // 5) + '>' + '-' * (20 - int(100 * seg_progress / seg_length // 5))        
        # Lane visualization
        lanes = ['-'] * current_segment['lanes']
        lanes[self.current_lane] = 'V'
        lane_vis = '|' + '|'.join(lanes) + '|'
        
        # Status output
        print(f"\nROAD {current_segment['type'].upper()} ({seg_progress}m/{seg_length}m) [{seg_vis}]")
        print(f"LANES: {lane_vis} | Speed Limit: {speed_limit}km/h")
        print(f"SPEED: {self.vehicle.speed:.1f}km/h {'OVERSPEED' if self.vehicle.speed > speed_limit+5 else ''} | "
              f"Position: {self.vehicle.position:.1f}m")
        
        # Control status
        print(f"THROTTLE: {self.controller.last_control.throttle:.2f} | "
              f"Brake: {'STOP' if self.controller.last_control.brake > 0 else '--'}")

    def run(self):
        self.running = True
        start_time = time.time()
        
        print("\nIntegrated ADAS Simulation Starting")
        print("--------------------------------------------------")
        self.logger.log("Simulation started", "info")
        
        try:
            self.process_manager.set_system_priority("high")
            self.process_manager.start()
            
            # Initialize previous_segment_idx for first comparison
            self.previous_segment_idx = self.scenario.current_segment_idx
            
            while self.running and (time.time() - start_time < self.config['simulation_duration']):
                time.sleep(0.1)
                if not self.process_manager.scheduler_thread.is_alive():
                    break
                    
        except (KeyboardInterrupt, Exception) as e:
            self.logger.log(f"Simulation interrupted: {str(e)}", "critical")
        finally:
            self.running = False
            self.process_manager.stop()
            
            duration = time.time() - start_time
            print(f"\nSimulation Completed ({duration:.1f}s)")
            print(f"Cycles: {self.cycle_count} | Final Speed: {self.vehicle.speed:.1f}km/h")
            print(f"Average Speed: {(self.vehicle.position/duration*3.6):.1f}km/h")
            self.logger.log("Simulation completed", "info")
            self.logger.shutdown()


class FaultInjector:
    def __init__(self, simulator: IntegratedADASSimulator):
        self.simulator = simulator
    
    def inject_deadline_miss(self, task_id="perception_processing"):
        fault = FaultEvent(
            FaultType.DEADLINE_MISS, task_id, time.time(),
            {"deadline": 80, "execution_time": 120, "overrun": 40}, 4
        )
        self.simulator.process_manager.fault_monitor.report_fault(fault)
        self.simulator.logger.log(f"Injected deadline miss in {task_id}", "test")
    
    def inject_execution_error(self, task_id="sensor_acquisition"):
        fault = FaultEvent(
            FaultType.EXECUTION_ERROR, task_id, time.time(),
            {"error": "Injected error"}, 4
        )
        self.simulator.process_manager.fault_monitor.report_fault(fault)
        self.simulator.logger.log(f"Injected error in {task_id}", "test")


def main():
    # Combine configuration
    config = {**SIMULATION_CONFIG, **SYSTEM_CONFIG}
    
    # Override simulation parameters
    config.update({
        'simulation_duration': 60,
        'sensor_update_rate': 0.1,
        # Remove the fixed default_speed so we use scenario-based speeds
        # The initial default_speed will still be used until the first scenario update
    })
    
    # Create and run simulator
    simulator = IntegratedADASSimulator(config)
    injector = FaultInjector(simulator)
    
    # Uncomment to enable fault injection testing
    # fault_thread = threading.Thread(target=lambda: [time.sleep(10), injector.inject_deadline_miss(), time.sleep(5), injector.inject_execution_error()])
    # fault_thread.daemon = True
    # fault_thread.start()
    
    simulator.run()


if __name__ == "__main__":
    mp.set_start_method('spawn')
    main()

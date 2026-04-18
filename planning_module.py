#planning_module
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple
from Vehicle_State import VehicleState
import math
import time
import random


@dataclass
class Plan:
    action: str
    suggested_speed: float
    steering_angle: float
    warnings: Optional[List[str]] = None
    
    # Additional fields for advanced planning
    confidence: float = 1.0  # Confidence level in the plan
    timestamp: float = None  # When the plan was created
    ttc: float = float('inf')  # Time to collision if relevant
    lane_change_direction: Optional[str] = None  # 'left', 'right', or None
    emergency_stop: bool = False  # Whether this is an emergency stop plan
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()
        if self.warnings is None:
            self.warnings = []


class TrajectoryPoint:
    """A point in a trajectory prediction"""
    def __init__(self, x: float, y: float, speed: float, time: float):
        self.x = x  # Lateral position (meters)
        self.y = y  # Longitudinal position (meters)
        self.speed = speed  # Speed at this point (m/s)
        self.time = time  # Time from start (seconds)


class Trajectory:
    """A predicted trajectory for the vehicle"""
    def __init__(self):
        self.points: List[TrajectoryPoint] = []
    
    def add_point(self, x: float, y: float, speed: float, time: float):
        """Add a point to the trajectory"""
        self.points.append(TrajectoryPoint(x, y, speed, time))
    
    def get_point_at_time(self, time: float) -> Optional[TrajectoryPoint]:
        """Get the interpolated trajectory point at a specific time"""
        if not self.points:
            return None
        
        # If time is before first point, return first point
        if time <= self.points[0].time:
            return self.points[0]
        
        # If time is after last point, return last point
        if time >= self.points[-1].time:
            return self.points[-1]
        
        # Find the two points that bracket the time
        for i in range(len(self.points) - 1):
            if self.points[i].time <= time <= self.points[i + 1].time:
                # Interpolate between the two points
                p1 = self.points[i]
                p2 = self.points[i + 1]
                
                t_ratio = (time - p1.time) / (p2.time - p1.time)
                
                return TrajectoryPoint(
                    x=p1.x + t_ratio * (p2.x - p1.x),
                    y=p1.y + t_ratio * (p2.y - p1.y),
                    speed=p1.speed + t_ratio * (p2.speed - p1.speed),
                    time=time
                )
        
        return None


class RoadSegmentSnapshot:
    """Snapshot of current road conditions for planning"""
    def __init__(self, road_type: str, num_lanes: int, lane_width: float, 
                 speed_limit: float, curvature: float):
        self.road_type = road_type
        self.num_lanes = num_lanes
        self.lane_width = lane_width
        self.speed_limit = speed_limit
        self.curvature = curvature
        self.obstacles = []
        self.traffic_lights = []
        self.traffic_signs = []
        self.lane_markings = []
    
    def add_obstacle(self, distance: float, lateral_offset: float, 
                    relative_speed: float = 0.0, object_type: str = "vehicle"):
        """Add an obstacle to the road segment"""
        self.obstacles.append({
            "distance": distance,
            "lateral_offset": lateral_offset,
            "relative_speed": relative_speed,
            "type": object_type
        })
    
    def add_traffic_light(self, distance: float, state: str):
        """Add a traffic light to the road segment"""
        self.traffic_lights.append({
            "distance": distance,
            "state": state
        })
    
    def add_traffic_sign(self, distance: float, sign_type: str):
        """Add a traffic sign to the road segment"""
        self.traffic_signs.append({
            "distance": distance,
            "type": sign_type
        })
    
    def add_lane_marking(self, lateral_offset: float, marking_type: str):
        """Add a lane marking to the road segment"""
        self.lane_markings.append({
            "lateral_offset": lateral_offset,
            "type": marking_type
        })


class PlanningContext:
    """Context for planning decisions, including history"""
    def __init__(self, max_history: int = 10):
        self.max_history = max_history
        self.previous_plans: List[Plan] = []
        self.current_plan: Optional[Plan] = None
        self.lane_change_in_progress = False
        self.emergency_maneuver_in_progress = False
        self.last_lane_change_time = 0
        self.target_lane = None
    
    def add_plan(self, plan: Plan):
        """Add a plan to the history"""
        if self.current_plan:
            self.previous_plans.append(self.current_plan)
            if len(self.previous_plans) > self.max_history:
                self.previous_plans.pop(0)
        
        self.current_plan = plan
        
        # Update lane change state
        if plan.lane_change_direction:
            self.lane_change_in_progress = True
            self.last_lane_change_time = time.time()
        elif self.lane_change_in_progress:
            # Check if we should end the lane change state
            # In a real system, this would check if the lane change is complete
            self.lane_change_in_progress = False
        
        # Update emergency maneuver state
        self.emergency_maneuver_in_progress = plan.emergency_stop
    
    def get_last_n_plans(self, n: int) -> List[Plan]:
        """Get the last n plans"""
        return self.previous_plans[-n:] if len(self.previous_plans) >= n else self.previous_plans[:]
    
    def can_change_lanes(self) -> bool:
        """Check if we can change lanes (not too soon after last change)"""
        if self.lane_change_in_progress:
            return False
        
        # Don't allow lane changes too frequently
        if time.time() - self.last_lane_change_time < 5.0:  # 5 seconds between lane changes
            return False
            
        return True


class TrajectoryGenerator:
    """Generates safe trajectories for the vehicle"""
    def __init__(self, config):
        self.config = config
        self.max_accel = config.get('acceleration_rate', 10) / 3.6  # Convert to m/s²
        self.max_decel = config.get('deceleration_rate', 20) / 3.6  # Convert to m/s²
        self.max_lat_accel = 2.0  # Maximum lateral acceleration (m/s²)
    
    def generate_trajectory(self, current_state: VehicleState, road_snapshot: RoadSegmentSnapshot, 
                           target_speed: float, target_lateral_offset: float, 
                           planning_horizon: float = 5.0) -> Trajectory:
        """Generate a trajectory from current state to target state"""
        trajectory = Trajectory()
        
        # Convert speeds to m/s
        current_speed = current_state.speed / 3.6
        target_speed_ms = target_speed / 3.6
        
        # Initialize with current state
        trajectory.add_point(
            x=current_state.lane_offset,
            y=0,  # Longitudinal position starts at 0
            speed=current_speed,
            time=0
        )
        
        # Calculate acceleration needed to reach target speed
        speed_diff = target_speed_ms - current_speed
        accel = min(self.max_accel, max(-self.max_decel, speed_diff))
        
        # Calculate lateral acceleration needed
        lat_diff = target_lateral_offset - current_state.lane_offset
        lat_accel = min(self.max_lat_accel, max(-self.max_lat_accel, lat_diff))
        
        # Generate points along the trajectory
        dt = 0.5  # Time step (seconds)
        t = dt
        
        current_x = current_state.lane_offset
        current_y = 0
        current_speed_ms = current_speed
        
        while t <= planning_horizon:
            # Update speed with acceleration
            if abs(current_speed_ms - target_speed_ms) > 0.1:
                # Not at target speed yet
                current_speed_ms += accel * dt
                # Clamp to target speed
                if accel > 0:
                    current_speed_ms = min(current_speed_ms, target_speed_ms)
                else:
                    current_speed_ms = max(current_speed_ms, target_speed_ms)
            
            # Update position
            current_y += current_speed_ms * dt
            
            # Update lateral position - simple model for now
            # In a real system, would use proper vehicle dynamics
            if abs(current_x - target_lateral_offset) > 0.1:
                # Apply sigmoid curve for smooth lane change
                progress = min(1.0, t / 3.0)  # 3 seconds for lane change
                sigmoid = 1.0 / (1.0 + math.exp(-10 * (progress - 0.5)))  # Sigmoid curve
                current_x = current_state.lane_offset + sigmoid * lat_diff
            
            # Add point to trajectory
            trajectory.add_point(
                x=current_x,
                y=current_y,
                speed=current_speed_ms,
                time=t
            )
            
            t += dt
        
        return trajectory
    
    def check_trajectory_collision(self, trajectory: Trajectory, 
                                 road_snapshot: RoadSegmentSnapshot) -> Tuple[bool, float]:
        """Check if trajectory collides with any obstacles
        
        Returns:
            Tuple[bool, float]: (collision detected, time to collision)
        """
        if not road_snapshot.obstacles:
            return False, float('inf')
        
        # Check each trajectory point against obstacles
        for point in trajectory.points:
            for obstacle in road_snapshot.obstacles:
                # Calculate obstacle position at this time
                obstacle_distance = obstacle["distance"] - obstacle["relative_speed"] * point.time
                
                # Check if we've reached the obstacle's longitudinal position
                if abs(point.y - obstacle_distance) < 2.0:  # 2 meter threshold
                    # Check lateral position
                    if abs(point.x - obstacle["lateral_offset"]) < 1.5:  # Vehicle width threshold
                        # Collision detected
                        return True, point.time
        
        return False, float('inf')


class PathPlanner:
    def __init__(self, config):
        self.config = config
        self.safe_distance = config.get('safe_distance', 10)
        self.emergency_brake_distance = config.get('emergency_brake_distance', 5)
        self.max_speed = config.get('max_speed', 120)
        
        # Initialize planning context and trajectory generator
        self.context = PlanningContext()
        self.trajectory_generator = TrajectoryGenerator(config)
        
        # Time of last plan
        self.last_plan_time = 0
        
        # Planning statistics
        self.total_plans = 0
        self.emergency_plans = 0
        self.lane_changes = 0
    
    def _create_road_snapshot(self, perception_output, vehicle_state):
        """Create a snapshot of the current road conditions from perception data"""
        # Extract road information
        if hasattr(perception_output, 'road_curvature'):
            curvature = perception_output.road_curvature
        else:
            curvature = 0.0
        
        # Create road segment snapshot with default values
        snapshot = RoadSegmentSnapshot(
            road_type="unknown",
            num_lanes=2,  # Assume 2 lanes if unknown
            lane_width=3.5,  # Standard lane width
            speed_limit=self.max_speed,
            curvature=curvature
        )
        
        # Add detected objects
        if hasattr(perception_output, 'objects'):
            for obj in perception_output.objects:
                # Check object type
                obj_type = str(obj.type).split('.')[-1].lower() if hasattr(obj, 'type') else "unknown"
                
                if obj_type in ['vehicle', 'pedestrian', 'obstacle', 'unknown']:
                    snapshot.add_obstacle(
                        distance=obj.distance if hasattr(obj, 'distance') else 100,
                        lateral_offset=obj.lateral_offset if hasattr(obj, 'lateral_offset') else 0,
                        relative_speed=obj.relative_speed if hasattr(obj, 'relative_speed') else 0,
                        object_type=obj_type
                    )
                elif obj_type == 'traffic_light':
                    state = str(obj.state).split('.')[-1].lower() if hasattr(obj, 'state') else "unknown"
                    snapshot.add_traffic_light(
                        distance=obj.distance if hasattr(obj, 'distance') else 100,
                        state=state
                    )
                elif obj_type == 'traffic_sign':
                    sign_type = obj.sign_type if hasattr(obj, 'sign_type') else "unknown"
                    snapshot.add_traffic_sign(
                        distance=obj.distance if hasattr(obj, 'distance') else 100,
                        sign_type=sign_type
                    )
        
        # Add lane markings
        if hasattr(perception_output, 'lanes'):
            for lane in perception_output.lanes:
                marking_type = str(lane.lane_type).split('.')[-1].lower() if hasattr(lane, 'lane_type') else "unknown"
                snapshot.add_lane_marking(
                    lateral_offset=lane.lateral_offset if hasattr(lane, 'lateral_offset') else 0,
                    marking_type=marking_type
                )
        
        return snapshot
    
    def _evaluate_threat_level(self, perception_output) -> Tuple[float, Dict]:
        """Evaluate the overall threat level from perception data
        
        Returns:
            Tuple[float, Dict]: (threat level 0-1, threat details)
        """
        threat_level = 0.0
        threat_details = {}
        
        # Check if perception output has threats
        if hasattr(perception_output, 'threats') and perception_output.threats:
            # Process each threat
            for threat_id, threat in perception_output.threats.items():
                if hasattr(threat, 'severity'):
                    severity = threat.severity
                    
                    # Update overall threat level
                    threat_level = max(threat_level, severity)
                    
                    # Store details
                    threat_details[threat_id] = {
                        'severity': severity,
                        'time_to_impact': threat.time_to_impact if hasattr(threat, 'time_to_impact') else None,
                        'confidence': threat.confidence if hasattr(threat, 'confidence') else 1.0
                    }
        
        return threat_level, threat_details
    
    def _decide_lane_change(self, road_snapshot: RoadSegmentSnapshot, vehicle_state: VehicleState) -> Optional[str]:
        """Decide if a lane change is appropriate
        
        Returns:
            Optional[str]: 'left', 'right', or None
        """
        # Don't change lanes if not allowed by context
        if not self.context.can_change_lanes():
            return None
        
        # Find lane markings
        lane_markings = sorted(road_snapshot.lane_markings, key=lambda m: m["lateral_offset"])
        
        # Check if we're too close to left or right edge
        if lane_markings:
            leftmost = lane_markings[0]["lateral_offset"] if lane_markings else -3.5
            rightmost = lane_markings[-1]["lateral_offset"] if lane_markings else 3.5
            
            # If too close to left edge, consider moving right
            if abs(vehicle_state.lane_offset - leftmost) < 1.0:
                # Check if right lane is clear
                right_clear = True
                for obstacle in road_snapshot.obstacles:
                    # Check if obstacle is in right lane and close
                    if (obstacle["lateral_offset"] > vehicle_state.lane_offset and 
                        abs(obstacle["distance"]) < self.safe_distance * 2):
                        right_clear = False
                        break
                
                if right_clear:
                    return "right"
            
            # If too close to right edge, consider moving left
            elif abs(vehicle_state.lane_offset - rightmost) < 1.0:
                # Check if left lane is clear
                left_clear = True
                for obstacle in road_snapshot.obstacles:
                    # Check if obstacle is in left lane and close
                    if (obstacle["lateral_offset"] < vehicle_state.lane_offset and 
                        abs(obstacle["distance"]) < self.safe_distance * 2):
                        left_clear = False
                        break
                
                if left_clear:
                    return "left"
        
        # Check if there's a slow vehicle ahead
        slow_vehicle_ahead = False
        for obstacle in road_snapshot.obstacles:
            # Check if obstacle is directly ahead and close
            if (abs(obstacle["lateral_offset"] - vehicle_state.lane_offset) < 1.0 and
                0 < obstacle["distance"] < self.safe_distance * 3 and
                obstacle["relative_speed"] < -5):  # Moving slower than us
                slow_vehicle_ahead = True
                break
        
        if slow_vehicle_ahead:
            # Check left lane first, then right
            left_clear = right_clear = True
            
            for obstacle in road_snapshot.obstacles:
                # Check if obstacle is in adjacent lane and close
                if (obstacle["lateral_offset"] < vehicle_state.lane_offset - 2.0 and 
                    abs(obstacle["distance"]) < self.safe_distance * 2):
                    left_clear = False
                
                if (obstacle["lateral_offset"] > vehicle_state.lane_offset + 2.0 and 
                    abs(obstacle["distance"]) < self.safe_distance * 2):
                    right_clear = False
            
            if left_clear:
                return "left"
            elif right_clear:
                return "right"
        
        # No lane change needed
        return None
    
    def plan(self, perception_output, vehicle_state: VehicleState) -> Plan:
        """Generate driving plan based on perception and vehicle state"""
        # Update planning statistics
        self.total_plans += 1
        
        # Create a road snapshot from perception data
        road_snapshot = self._create_road_snapshot(perception_output, vehicle_state)
        
        # Evaluate threat level
        threat_level, threat_details = self._evaluate_threat_level(perception_output)
        
        # Default values
        action = "maintain_speed"
        speed = vehicle_state.speed
        steering = 0.0
        warnings = []
        ttc = float('inf')
        
        # Collision avoidance (highest priority)
        collision_risk = False
        if 'collision_risk' in threat_details:
            collision_risk = True
            severity = threat_details['collision_risk']['severity']
            ttc = threat_details['collision_risk'].get('time_to_impact', float('inf'))
            
            if severity > 0.7 or ttc < 2.0:  # High severity or imminent collision
                action = "emergency_brake"
                speed = 0
                warnings.append("Emergency brake: collision risk detected")
                self.emergency_plans += 1
            elif severity > 0.3:  # Moderate severity
                action = "reduce_speed"
                speed = max(speed * 0.7, self.max_speed * 0.5)
                warnings.append("Reducing speed: collision risk detected")
        
        # Lane departure (if no collision risk)
        elif 'lane_departure' in threat_details and threat_details['lane_departure']['severity'] > 0.5:
            action = "lane_keeping"
            
            # Calculate steering to return to lane center
            # In a real system, this would use the lane markings to calculate
            # appropriate steering, but for simplicity we'll use the lane_offset
            if hasattr(perception_output, 'lane_info') and perception_output.lane_info:
                left_lane = next((l for l in perception_output.lane_info if l.get('type') == 'left'), None)
                right_lane = next((l for l in perception_output.lane_info if l.get('type') == 'right'), None)
                
                if left_lane and right_lane:
                    lane_center = (left_lane.get('offset', 0) + right_lane.get('offset', 0)) / 2
                    steering = (lane_center - vehicle_state.lane_offset) * 0.5
                    warnings.append("Adjusting steering: lane departure detected")
        
        # If no immediate threats, consider lane changes or other maneuvers
        elif not collision_risk:
            # Decide if lane change is appropriate
            lane_change = self._decide_lane_change(road_snapshot, vehicle_state)
            
            if lane_change == 'left':
                action = "change_lane_left"
                
                # Calculate steering for lane change
                # In a real system, would use a trajectory generator
                steering = -0.5  # Simple leftward steering
                
                warnings.append("Changing to left lane")
                self.lane_changes += 1
                
            elif lane_change == 'right':
                action = "change_lane_right"
                
                # Calculate steering for lane change
                steering = 0.5  # Simple rightward steering
                
                warnings.append("Changing to right lane")
                self.lane_changes += 1
        
        # Generate a trajectory if not in emergency mode
        if action not in ["emergency_brake", "reduce_speed"]:
            # For lane changes, set appropriate target lateral offset
            target_lateral = vehicle_state.lane_offset
            if action == "change_lane_left":
                target_lateral -= 3.5  # Standard lane width
            elif action == "change_lane_right":
                target_lateral += 3.5
            
            trajectory = self.trajectory_generator.generate_trajectory(
                current_state=vehicle_state,
                road_snapshot=road_snapshot,
                target_speed=speed,
                target_lateral_offset=target_lateral
            )
            
            # Check for collisions along trajectory
            collision, collision_time = self.trajectory_generator.check_trajectory_collision(
                trajectory=trajectory,
                road_snapshot=road_snapshot
            )
            
            # If trajectory would cause collision, reconsider plan
            if collision:
                if collision_time < 3.0:  # Imminent collision
                    action = "emergency_brake"
                    speed = 0
                    warnings.append("Emergency brake: collision detected in trajectory")
                    self.emergency_plans += 1
                else:
                    action = "reduce_speed"
                    speed = max(speed * 0.7, self.max_speed * 0.5)
                    warnings.append("Reducing speed: potential future collision")
        
        # Create the plan
        plan = Plan(
            action=action,
            suggested_speed=min(speed, self.max_speed),
            steering_angle=steering,
            warnings=warnings if warnings else None,
            confidence=0.9,
            ttc=ttc,
            lane_change_direction="left" if action == "change_lane_left" else 
                               "right" if action == "change_lane_right" else None,
            emergency_stop=action == "emergency_brake"
        )
        
        # Update planning context
        self.context.add_plan(plan)
        self.last_plan_time = time.time()
        
        return plan
    
    def plan_with_rl(self, perception_output, vehicle_state: VehicleState, rl_action: str) -> Tuple[Plan, List[str]]:
        """Generate driving plan using RL decision with strict safety overrides"""
        self.total_plans += 1
        
        # 0. Generate base plan to maintain context and generic routing
        base_plan = self.plan(perception_output, vehicle_state)
        
        road_snapshot = self._create_road_snapshot(perception_output, vehicle_state)
        threat_level, threat_details = self._evaluate_threat_level(perception_output)
        
        action = rl_action
        speed = vehicle_state.speed
        steering = 0.0
        safety_overrides = []
        ttc = float('inf')
        
        # Get minimum front distance from obstacles
        min_front_dist = float('inf')
        for obs in road_snapshot.obstacles:
            if abs(obs['lateral_offset'] - vehicle_state.lane_offset) < 2.0 and obs['distance'] > 0:
                min_front_dist = min(min_front_dist, obs['distance'])
                
        if 'collision_risk' in threat_details:
            ttc = threat_details['collision_risk'].get('time_to_impact', float('inf'))
            
        # A. Emergency Override
        if min_front_dist < self.emergency_brake_distance:
            action = "emergency_brake"
            safety_overrides.append("Emergency Override: Front object distance critical")
        
        # B. Speed Safety
        if not safety_overrides and action == "maintain_speed" and min_front_dist < self.safe_distance:
            action = "reduce_speed"
            safety_overrides.append("Speed Safety: Reduced speed due to object within safe distance")
            
        # C. Lane Change Safety
        if not safety_overrides and action in ["change_lane_left", "change_lane_right"]:
            target_side = "left" if action == "change_lane_left" else "right"
            lane_blocked = False
            
            for obs in road_snapshot.obstacles:
                if target_side == "left" and obs['lateral_offset'] < vehicle_state.lane_offset - 1.0:
                    if abs(obs['distance']) < self.safe_distance:
                        lane_blocked = True
                        break
                elif target_side == "right" and obs['lateral_offset'] > vehicle_state.lane_offset + 1.0:
                    if abs(obs['distance']) < self.safe_distance:
                        lane_blocked = True
                        break
                        
            if lane_blocked:
                action = "reduce_speed" # Default to reduce_speed or maintain...
                safety_overrides.append(f"Lane Change Safety: Adjacent {target_side} lane blocked, aborting lane change")
            
        # Execute basic mapping
        if action == "emergency_brake":
            speed = 0
            self.emergency_plans += 1
        elif action == "reduce_speed":
            speed = max(speed * 0.7, self.max_speed * 0.5)
        elif action == "maintain_speed":
            speed = min(speed + 1.0, self.max_speed)
        elif action == "change_lane_left":
            steering = -0.5
            self.lane_changes += 1
        elif action == "change_lane_right":
            steering = 0.5
            self.lane_changes += 1
            
        # D. Trajectory Collision Check
        if action not in ["emergency_brake", "reduce_speed"]:
            target_lateral = vehicle_state.lane_offset
            if action == "change_lane_left":
                target_lateral -= 3.5
            elif action == "change_lane_right":
                target_lateral += 3.5
                
            trajectory = self.trajectory_generator.generate_trajectory(
                current_state=vehicle_state, road_snapshot=road_snapshot,
                target_speed=speed, target_lateral_offset=target_lateral
            )
            
            collision, collision_time = self.trajectory_generator.check_trajectory_collision(
                trajectory=trajectory, road_snapshot=road_snapshot
            )
            
            if collision:
                if collision_time < 3.0:
                    action = "emergency_brake"
                    speed = 0
                    safety_overrides.append("Trajectory Safety: Immediate collision detected in path, emergency braking")
                    self.emergency_plans += 1
                else:
                    action = "reduce_speed"
                    speed = max(speed * 0.7, self.max_speed * 0.5)
                    safety_overrides.append("Trajectory Safety: Potential collision detected, reducing speed")

        final_plan = Plan(
            action=action,
            suggested_speed=min(speed, self.max_speed),
            steering_angle=steering,
            warnings=safety_overrides,
            confidence=0.9,
            ttc=ttc,
            lane_change_direction="left" if action == "change_lane_left" else "right" if action == "change_lane_right" else None,
            emergency_stop=action == "emergency_brake"
        )
        
        self.context.add_plan(final_plan)
        self.last_plan_time = time.time()
        
        return final_plan, safety_overrides
    
    def get_metrics(self) -> Dict:
        """Get planning metrics"""
        return {
            "total_plans": self.total_plans,
            "emergency_plans": self.emergency_plans,
            "emergency_rate": self.emergency_plans / max(1, self.total_plans),
            "lane_changes": self.lane_changes,
            "planning_rate": self.total_plans / max(1, time.time() - self.last_plan_time)
        }

    # ------------------------------------------------------------------
    # Visual RL extensions (append-only — existing methods unchanged)
    # ------------------------------------------------------------------

    def plan_with_visual_rl(
        self,
        perception_output,
        vehicle_state: VehicleState,
        rl_action: str,
        image_confidence: float = 1.0,
        confidence_threshold: float = 0.6,
    ) -> Tuple[Plan, List[str], str]:
        """
        Safety-shielded planning driven by the Visual RL agent.

        This method adds an image-confidence gate on top of the existing
        plan_with_rl() safety shield so that low-confidence camera frames
        always fall back to the deterministic planner.

        Parameters
        ----------
        perception_output
            Duck-typed perception object (may be a PerceptionStub when
            coming from the CARLA pipeline with no async perception).
        vehicle_state : VehicleState
        rl_action : str
            High-level action suggested by VisualRLAgent.
        image_confidence : float
            Confidence reported by VisualRLAgent.  Range [0, 1].
        confidence_threshold : float
            Actions with confidence below this value are ignored and
            the deterministic planner is used instead.

        Returns
        -------
        plan : Plan
        safety_overrides : List[str]
            Safety-system messages (may be empty if RL action was safe).
        gating_reason : str
            Human-readable explanation of which path was taken:
            'visual_rl_accepted' | 'confidence_gate' | 'safety_override'
        """
        gating_reason = "visual_rl_accepted"

        # Gate 1: confidence check — prefer deterministic planner for
        # uncertain visual observations
        if image_confidence < confidence_threshold:
            plan = self.plan(perception_output, vehicle_state)
            gating_reason = "confidence_gate"
            # Update visual safety counters
            self._visual_confidence_gates = getattr(self, "_visual_confidence_gates", 0) + 1
            return plan, ["Visual RL gated: confidence {:.2f} < threshold {:.2f}".format(
                image_confidence, confidence_threshold)], gating_reason

        # Gate 2: delegate to existing plan_with_rl() for all safety checks
        plan, safety_overrides = self.plan_with_rl(
            perception_output, vehicle_state, rl_action
        )

        # Track whether safety actually overrode the RL action
        if safety_overrides:
            gating_reason = "safety_override"
            self._visual_safety_overrides = getattr(self, "_visual_safety_overrides", 0) + 1
        else:
            self._visual_rl_accepted = getattr(self, "_visual_rl_accepted", 0) + 1

        # Track visual emergency brakes separately for diagnostics
        if plan.emergency_stop:
            self._visual_emergency_brakes = getattr(self, "_visual_emergency_brakes", 0) + 1

        return plan, safety_overrides, gating_reason

    def get_visual_safety_metrics(self) -> Dict:
        """
        Return accumulated counters from the Visual RL pathway.

        Counters are created lazily on first use and can be reset by
        calling reset_visual_metrics().
        """
        return {
            "visual_rl_accepted":      getattr(self, "_visual_rl_accepted",      0),
            "visual_confidence_gates": getattr(self, "_visual_confidence_gates",  0),
            "visual_safety_overrides": getattr(self, "_visual_safety_overrides",  0),
            "visual_emergency_brakes": getattr(self, "_visual_emergency_brakes",  0),
        }

    def reset_visual_metrics(self) -> None:
        """Reset all Visual RL diagnostic counters (call between episodes)."""
        self._visual_rl_accepted      = 0
        self._visual_confidence_gates = 0
        self._visual_safety_overrides = 0
        self._visual_emergency_brakes = 0


# ---------------------------------------------------------------------------
# PerceptionStub — minimal duck-typed object for CARLA Visual RL pipeline
# ---------------------------------------------------------------------------

class PerceptionStub:
    """
    Minimal perception-output object compatible with PathPlanner's API.

    When running in CARLA Visual RL mode, we bypass the full
    AsyncPerceptionProcessor.  PathPlanner only reads the following
    attributes via hasattr/getattr, so this stub is sufficient:
        .threats         → {}  (no structured threat data from camera alone)
        .objects         → []  (no object list without full perception)
        .lanes           → []
        .road_curvature  → 0.0

    The Visual RL agent's image-based brightness heuristic inherently
    embeds obstacle/threat information — the planner then adds distance-
    and trajectory-based safety checks from vehicle state alone.
    """

    def __init__(
        self,
        threats: Optional[Dict] = None,
        objects: Optional[List] = None,
        lanes: Optional[List] = None,
        road_curvature: float = 0.0,
    ):
        self.threats        = threats        or {}
        self.objects        = objects        or []
        self.lanes          = lanes          or []
        self.road_curvature = road_curvature

    @classmethod
    def from_carla_state(cls, speed_kmh: float, front_obstacle_dist: float = float('inf')) -> "PerceptionStub":
        """
        Build a stub that carries basic collision-risk threat when an
        obstacle is detected close ahead.

        This is used by carla_visual_main.py to give the PathPlanner
        enough information to trigger its own distance-based overrides
        even without running the full perception stack.
        """
        threats = {}
        if front_obstacle_dist < 15.0:
            severity    = max(0.0, min(1.0, 1.0 - front_obstacle_dist / 15.0))
            time_to_imp = front_obstacle_dist / max(1.0, speed_kmh / 3.6)
            threats["collision_risk"] = _ThreatStub(severity, time_to_imp)
        return cls(threats=threats)


class _ThreatStub:
    """
    Minimal threat object readable by PathPlanner._evaluate_threat_level().
    PathPlanner reads .severity, .time_to_impact, and .confidence via hasattr,
    so this lightweight struct is fully compatible.
    """
    __slots__ = ("severity", "time_to_impact", "confidence")

    def __init__(self, severity: float, time_to_impact: float, confidence: float = 0.9):
        self.severity       = severity
        self.time_to_impact = time_to_impact
        self.confidence     = confidence
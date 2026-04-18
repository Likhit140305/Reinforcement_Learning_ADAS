#Controller 
from dataclasses import dataclass
from planning_module import Plan
import math
import random

@dataclass
class ControlCommand:
    """Command for vehicle control"""
    throttle: float
    brake: float
    steering: float
    alerts: list
    target_speed: float  # Required positional argument
    steering_angle: float  # Required positional argument
    
    # Optional action for display
    action: str = "maintain"



class VehicleController:
    def __init__(self, config):
        self.config = config
        self.max_speed = config.get('max_speed', 120)
        self.default_speed = config.get('default_speed', 50)
        self.last_control = None
        
        # Controller tuning parameters
        self.steering_gain = 1.2      # How aggressively to steer toward target
        self.throttle_gain = 1.0      # How aggressively to accelerate
        self.brake_gain = 1.5         # How aggressively to brake
        self.speed_margin = 5.0       # Speed margin before applying brakes
        
        # Driving style parameters (can be adjusted for different driver types)
        self.smoothness = 0.8         # 0.0 to 1.0, higher values mean smoother control
        self.assertiveness = 0.7      # 0.0 to 1.0, higher values mean more aggressive driving
        
        # Internal state for simulating realistic control
        self.last_throttle = 0.0
        self.last_brake = 0.0
        self.last_steering = 0.0
        self.cruise_active = False
    
    def _smooth_control(self, new_value, old_value, smoothing_factor=None):
        """Apply smoothing to control inputs for human-like control"""
        if smoothing_factor is None:
            smoothing_factor = self.smoothness
            
        # Add small random variations for human-like control
        random_factor = random.uniform(-0.05, 0.05)
        new_value += random_factor
        
        # Apply smoothing
        return old_value * smoothing_factor + new_value * (1 - smoothing_factor)
    
    def _calculate_steering(self, plan, lane_offset):
        """Calculate steering based on lane position and road curvature"""
        # Base steering on difference between current and target lane position
        lane_error = plan.steering_angle - lane_offset
        
        # Calculate basic steering angle, more aggressive for larger errors
        steering = lane_error * self.steering_gain
        
        # Limit maximum steering angle based on speed (higher speed = gentler steering)
        max_angle = 0.8
        steering = max(-max_angle, min(max_angle, steering))
        
        # Apply smoothing for realistic human control
        steering = self._smooth_control(steering, self.last_steering, 0.7)
        
        return steering
    
    def _calculate_throttle_brake(self, current_speed, target_speed):
        """Calculate throttle and brake based on speed difference"""
        speed_diff = target_speed - current_speed
        
        # Default values
        throttle = 0.0
        brake = 0.0
        
        # Acceleration case
        if speed_diff > 0:
            # More throttle when speed difference is larger
            throttle_factor = min(1.0, abs(speed_diff) / 20.0)
            base_throttle = 0.6 + (0.4 * throttle_factor * self.assertiveness)
            
            # Apply smoothing
            throttle = self._smooth_control(base_throttle, self.last_throttle)
            
        # Deceleration case
        elif speed_diff < -self.speed_margin:
            # Stronger braking when the speed difference is larger
            brake_factor = min(1.0, abs(speed_diff) / 30.0)
            base_brake = 0.3 + (0.7 * brake_factor)
            
            # Apply smoothing
            brake = self._smooth_control(base_brake, self.last_brake)
            throttle = 0.0
            
        # Cruising case - minor adjustments
        else:
            # Maintain speed with gentle throttle
            throttle = self._smooth_control(0.4, self.last_throttle, 0.9)
            
        return throttle, brake
    
    def execute(self, plan: Plan) -> ControlCommand:
        """Execute the plan and generate control commands"""
        # Calculate steering based on road curvature and lane position
        steering = self._calculate_steering(plan, 0)  # using zero since plan already includes lane offset
        
        # Calculate throttle and brake based on speed difference
        target_speed = plan.suggested_speed
        current_speed = plan.suggested_speed  # We'll use the suggested speed as our "current" speed
                                              # since we don't have the actual vehicle speed here
        
        # Determine action based on plan
        action = plan.action
        
        # Adjust control based on specific actions
        if action == "emergency_brake":
            throttle = 0.0
            brake = 1.0
            steering = min(0.3, max(-0.3, steering))  # Limit steering during emergency braking
        elif action == "reduce_speed":
            throttle, brake = self._calculate_throttle_brake(current_speed, target_speed * 0.7)
        else:
            # Normal driving
            throttle, brake = self._calculate_throttle_brake(current_speed, target_speed)
            
        # Apply additional driver-style variations
        if self.assertiveness > 0.7:
            # More aggressive driving
            throttle *= 1.1
            brake *= 1.2
        elif self.assertiveness < 0.3:
            # More cautious driving
            throttle *= 0.9
            brake *= 1.1
        
        # Ensure values are within limits
        throttle = max(0.0, min(1.0, throttle))
        brake = max(0.0, min(1.0, brake))
        
        # Store values for next cycle's smoothing
        self.last_throttle = throttle
        self.last_brake = brake
        self.last_steering = steering
        
        
        control_cmd = ControlCommand(
            throttle=throttle,
            brake=brake,
            steering=steering,
            alerts=plan.warnings,
            target_speed=target_speed,
            steering_angle=plan.steering_angle,
            action=action
        )
        
        # Store last control command
        self.last_control = control_cmd  # <- Add this line
        
        return control_cmd
    
    
        
        
        
        
        
        
        
        
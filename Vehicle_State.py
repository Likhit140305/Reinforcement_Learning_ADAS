# Vehicle_State.py
from dataclasses import dataclass
from typing import Optional

@dataclass
class VehicleState:
    speed: float = 0.0
    position: float = 0.0
    lane_offset: float = 0.0
    brake_status: bool = False
    steering_angle: float = 0.0
    warnings: Optional[list] = None

    def update(self, control):
        """Update vehicle state based on control commands"""
        # Try different common speed attribute names
        speed_attrs = ['target_speed', 'suggested_speed', 'speed']
        for attr in speed_attrs:
            if hasattr(control, attr):
                self.speed = getattr(control, attr)
                break
        else:
            self.speed = 0.0  # Default if no speed attribute found
            
        self.steering_angle = getattr(control, 'steering_angle', 0.0)
        self.brake_status = getattr(control, 'brake', 0) > 0
        
        # Optional: Store warnings if they exist
        if hasattr(control, 'warnings'):
            self.warnings = control.warnings
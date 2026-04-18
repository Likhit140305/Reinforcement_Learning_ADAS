# sensors/radar.py
import time
import random
import numpy as np
from dataclasses import dataclass
from typing import List, Dict

@dataclass
class RadarData:
    timestamp: float
    objects: List[Dict]
    closest_object: Dict

class RadarSimulator:
    def __init__(self, config):
        self.config = config
        self.detection_prob = config.get('radar_detection_prob', 0.7)
        self.max_range = config.get('radar_max_range', 150)
        self.fov = config.get('radar_fov', 30)
        
    def sense(self, relative_speed: float = 0.0) -> RadarData:
        """Generate realistic radar data with physics-based modeling"""
        objects = []
        
        # Physics-based detection probability
        speed_effect = 1 - min(1, abs(relative_speed)/100)
        prob = self.detection_prob * speed_effect
        
        if random.random() < prob:
            # Generate object with realistic properties
            distance = random.uniform(5, self.max_range)
            objects.append({
                'distance': distance,
                'relative_speed': relative_speed + random.gauss(0, 2),
                'angle': random.uniform(-self.fov/2, self.fov/2),
                'rcs': random.uniform(1, 10),  # Radar cross-section
                'confidence': min(0.99, prob + random.uniform(-0.1, 0.1))
            })
        
        # Find closest object
        closest = min(objects, key=lambda x: x['distance']) if objects else {
            'distance': float('inf'),
            'relative_speed': 0,
            'angle': 0
        }
        
        return RadarData(time.time(), objects, closest)
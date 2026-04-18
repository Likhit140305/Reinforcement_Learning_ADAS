import time
import random
from dataclasses import dataclass
from typing import List, Dict
from config import SIMULATION_CONFIG

@dataclass
class CameraData:
    timestamp: float
    objects: List[Dict]
    lanes: List[Dict]

class CameraSimulator:
    def __init__(self, config=None):
        self.config = config or SIMULATION_CONFIG
    
    def capture(self, lane_offset=0, road_curvature=0, obstacle_distance=float('inf')):
        objects = self._generate_objects(obstacle_distance)
        lanes = self._generate_lanes(lane_offset, road_curvature)
        return CameraData(time.time(), objects, lanes)
    
    def _generate_objects(self, obstacle_distance):
        objects = []
        if random.random() > 0.3:
            objects.append({
                'type': random.choice(['car', 'truck', 'pedestrian']),
                'distance': random.uniform(10, 100),
                'lateral_offset': random.uniform(-2, 2),
                'confidence': random.uniform(0.7, 0.99)
            })
        if obstacle_distance < 50:
            objects.append({
                'type': 'obstacle',
                'distance': obstacle_distance,
                'lateral_offset': random.uniform(-1.5, 1.5),
                'confidence': 0.95
            })
        return objects
    
    def _generate_lanes(self, lane_offset, curvature):
        half_width = self.config['lane_width'] / 2
        return [{
            'type': 'left',
            'curvature': curvature + random.uniform(-0.01, 0.01),
            'offset': lane_offset - half_width + random.uniform(-0.1, 0.1)
        }, {
            'type': 'right',
            'curvature': curvature + random.uniform(-0.01, 0.01),
            'offset': lane_offset + half_width + random.uniform(-0.1, 0.1)
        }]
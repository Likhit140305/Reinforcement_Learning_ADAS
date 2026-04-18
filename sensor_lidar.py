import time
import random
import numpy as np
from dataclasses import dataclass

@dataclass
class LidarData:
    timestamp: float
    point_cloud: np.ndarray
    closest_object: dict  # Must include 'distance' key

class LidarSimulator:
    def __init__(self, config):
        self.config = config
    
    def generate_point_cloud(self, closest_object=float('inf')) -> np.ndarray:
        """Generate point cloud with optional obstacle focus"""
        points = []
        
        # Always generate some background noise points
        for _ in range(70):
            points.append([
                random.uniform(-5, 5),
                random.uniform(0, 100),
                random.uniform(-1, 1)
            ])
        
        # Generate concentrated points if obstacle is close
        if closest_object < 50:
            for _ in range(30):
                points.append([
                    random.uniform(-2, 2),  # Lateral spread
                    closest_object + random.uniform(-1, 1),  # Distance with noise
                    random.uniform(-0.5, 0.5)  # Vertical spread
                ])
        
        return np.array(points)
    
    def get_closest_object(self, points: np.ndarray) -> dict:
        """Calculate closest object from point cloud"""
        if len(points) > 0:
            min_distance = float(np.min(points[:, 1]))  # Minimum distance in y-axis
            return {
                'distance': min_distance,
                'position': points[np.argmin(points[:, 1])]
            }
        return {'distance': float('inf'), 'position': None}
    
    def scan(self, closest_object=float('inf')) -> LidarData:
        """Main scanning method with obstacle awareness"""
        points = self.generate_point_cloud(closest_object)
        closest = self.get_closest_object(points)
        
        # If we have a closer object from external input
        if closest_object < closest['distance']:
            closest = {
                'distance': closest_object,
                'position': None  # Unknown position for external object
            }
            
        return LidarData(
            timestamp=time.time(),
            point_cloud=points,
            closest_object=closest
        )
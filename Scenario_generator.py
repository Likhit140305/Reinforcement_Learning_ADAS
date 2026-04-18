#Scenario Generator
import random

class ScenarioGenerator:
    """Generate realistic driving scenarios including turns, lane changes, and traffic"""
    
    def __init__(self, config):
        self.config = config
        self.road_segments = []
        self.traffic_vehicles = []
        self.current_segment_idx = 0
        self.segment_progress = 0.0
        self.generate_road_network()
        
    def generate_road_network(self):
        """Create a sequence of road segments representing a journey"""
        # Road type options: 'straight', 'curve_left', 'curve_right', 'intersection', 'highway'
        
        # Starting with city roads
        self.road_segments.extend([
            {'type': 'straight', 'length': 200, 'lanes': 2, 'speed_limit': 50},
            {'type': 'curve_right', 'length': 100, 'lanes': 2, 'speed_limit': 40},
            {'type': 'straight', 'length': 150, 'lanes': 2, 'speed_limit': 50},
            {'type': 'intersection', 'length': 30, 'lanes': 3, 'speed_limit': 30, 'turn': 'left'},
            {'type': 'straight', 'length': 300, 'lanes': 3, 'speed_limit': 60},
        ])
        
        # Highway section
        self.road_segments.extend([
            {'type': 'highway_entrance', 'length': 200, 'lanes': 3, 'speed_limit': 80},
            {'type': 'highway', 'length': 500, 'lanes': 3, 'speed_limit': 100},
            {'type': 'curve_left', 'length': 300, 'lanes': 3, 'speed_limit': 80},
            {'type': 'highway', 'length': 400, 'lanes': 3, 'speed_limit': 100},
            {'type': 'highway_exit', 'length': 200, 'lanes': 2, 'speed_limit': 60},
        ])
        
        # Return to city
        self.road_segments.extend([
            {'type': 'curve_right', 'length': 150, 'lanes': 2, 'speed_limit': 50},
            {'type': 'straight', 'length': 200, 'lanes': 2, 'speed_limit': 50},
            {'type': 'intersection', 'length': 30, 'lanes': 2, 'speed_limit': 30, 'turn': 'right'},
            {'type': 'straight', 'length': 100, 'lanes': 2, 'speed_limit': 50}
        ])
        
        # Generate traffic for each segment
        for segment in self.road_segments:
            self._generate_traffic_for_segment(segment)
    
    def _generate_traffic_for_segment(self, segment):
        """Generate other vehicles in this road segment"""
        traffic_density = 0.3  # 0.0 to 1.0 density of traffic
        
        if segment['type'] == 'highway':
            traffic_density = 0.6  # Highways have more traffic
        
        # Number of vehicles based on segment length and traffic density
        num_vehicles = int(segment['length'] * traffic_density / 50)  # One vehicle per 50m at density 1.0
        
        segment['traffic'] = []
        for _ in range(num_vehicles):
            vehicle = {
                'distance': random.uniform(0, segment['length']),  # Position in segment
                'lane': random.randint(0, segment['lanes'] - 1),   # Lane number (0-indexed)
                'speed': random.uniform(0.7, 1.1) * segment['speed_limit'],  # Speed relative to limit
                'type': random.choice(['car', 'truck', 'car', 'car']),  # More cars than trucks
                'behavior': random.choice(['normal', 'slow', 'aggressive', 'lane_change'])
            }
            segment['traffic'].append(vehicle)
            
    def get_current_segment(self):
        """Get the current road segment based on vehicle position"""
        if self.current_segment_idx >= len(self.road_segments):
            # Loop back to beginning if we reach the end
            self.current_segment_idx = 0
            self.segment_progress = 0.0
            
        return self.road_segments[self.current_segment_idx]
    
    def update_position(self, vehicle_position, last_position):
        """Update segment index and progress based on vehicle position"""
        distance_traveled = vehicle_position - last_position
        
        if distance_traveled <= 0:
            return self.get_current_segment()
        
        # Update progress within current segment
        current_segment = self.road_segments[self.current_segment_idx]
        self.segment_progress += distance_traveled
        
        # Move to next segment if we've completed the current one
        while self.segment_progress >= current_segment['length']:
            self.segment_progress -= current_segment['length']
            self.current_segment_idx = (self.current_segment_idx + 1) % len(self.road_segments)
            current_segment = self.road_segments[self.current_segment_idx]
            
        return current_segment
    
    def get_road_curvature(self, segment):
        """Calculate road curvature based on segment type"""
        base_curvature = 0.0
        
        if segment['type'] == 'curve_left':
            base_curvature = -0.03
        elif segment['type'] == 'curve_right':
            base_curvature = 0.03
        elif segment['type'] == 'intersection':
            if segment.get('turn') == 'left':
                base_curvature = -0.05
            elif segment.get('turn') == 'right':
                base_curvature = 0.05
        
        # Add some variation
        return base_curvature + random.uniform(-0.01, 0.01)
    
    def get_lane_targets(self, segment, vehicle_lane):
        """Get target lane positions based on current lane and segment"""
        lane_width = self.config.get('lane_width', 3.5)
        num_lanes = segment['lanes']
        
        # Calculate centers of all lanes
        lane_centers = [lane_width * (i - (num_lanes - 1) / 2) for i in range(num_lanes)]
        
        # Current lane center
        if vehicle_lane >= num_lanes:
            vehicle_lane = num_lanes - 1
        
        current_lane_center = lane_centers[vehicle_lane]
        
        # Detect if we need to change lanes for upcoming turns or intersections
        next_segment_idx = (self.current_segment_idx + 1) % len(self.road_segments)
        next_segment = self.road_segments[next_segment_idx]
        
        # If approaching an intersection with a turn, move to appropriate lane
        if segment['type'] == 'straight' and next_segment['type'] == 'intersection':
            if next_segment.get('turn') == 'left' and vehicle_lane != 0:
                # Need to be in leftmost lane for left turn
                return current_lane_center, lane_centers[0]
            elif next_segment.get('turn') == 'right' and vehicle_lane != num_lanes - 1:
                # Need to be in rightmost lane for right turn
                return current_lane_center, lane_centers[num_lanes - 1]
        
        # If on highway and approaching exit, move to right lane
        if segment['type'] == 'highway' and next_segment['type'] == 'highway_exit' and vehicle_lane != num_lanes - 1:
            return current_lane_center, lane_centers[num_lanes - 1]
            
        # Random lane change (less likely)
        if random.random() < 0.02:  # 2% chance of random lane change
            target_lane = max(0, min(num_lanes - 1, vehicle_lane + random.choice([-1, 1])))
            return current_lane_center, lane_centers[target_lane]
            
        # Default: stay in current lane
        return current_lane_center, current_lane_center
        
    def get_target_speed(self, segment, obstacles_present=False):
        """Get target speed based on road segment and conditions"""
        speed_limit = segment['speed_limit']
        
        # Reduce speed for curves and intersections
        if segment['type'] in ['curve_left', 'curve_right']:
            speed_limit *= 0.8
        elif segment['type'] == 'intersection':
            speed_limit *= 0.6
            
        # Reduce speed if obstacles are present
        if obstacles_present:
            speed_limit *= 0.7
            
        # Add some human-like variation (not everyone drives exactly at speed limit)
        variation = random.uniform(-5, 5)
        
        return max(20, min(speed_limit + variation, self.config.get('max_speed', 120)))
        
    def get_nearby_vehicles(self, segment, vehicle_position, vehicle_lane):
        """Get information about nearby vehicles for collision avoidance"""
        nearby = {
            'front': {'distance': float('inf'), 'speed': 0},
            'left': {'distance': float('inf'), 'speed': 0},
            'right': {'distance': float('inf'), 'speed': 0},
        }
        
        # Check if lane exists on left and right
        has_left_lane = vehicle_lane > 0
        has_right_lane = vehicle_lane < segment['lanes'] - 1
        
        # Calculate relative positions to other vehicles
        for other in segment.get('traffic', []):
            # Skip vehicles behind us
            other_pos = other['distance']
            if other_pos < self.segment_progress:
                # Vehicle is behind us in this segment
                continue
                
            relative_distance = other_pos - self.segment_progress
            
            # Check vehicles in our lane
            if other['lane'] == vehicle_lane and relative_distance < nearby['front']['distance']:
                nearby['front']['distance'] = relative_distance
                nearby['front']['speed'] = other['speed']
                
            # Check vehicles in left lane
            elif has_left_lane and other['lane'] == vehicle_lane - 1:
                # Only consider vehicles close to our position
                if abs(relative_distance) < 20 and abs(relative_distance) < abs(nearby['left']['distance']):
                    nearby['left']['distance'] = relative_distance
                    nearby['left']['speed'] = other['speed']
                    
            # Check vehicles in right lane
            elif has_right_lane and other['lane'] == vehicle_lane + 1:
                # Only consider vehicles close to our position
                if abs(relative_distance) < 20 and abs(relative_distance) < abs(nearby['right']['distance']):
                    nearby['right']['distance'] = relative_distance
                    nearby['right']['speed'] = other['speed']
        
        return nearby
        
    def add_dynamic_events(self):
        """Add dynamic events like sudden obstacles or traffic changes"""
        # This can be extended to create more interesting scenarios
        # For now, we'll just add a random traffic jam in one segment
        
        if len(self.road_segments) > 3:
            # Choose a random segment for a traffic jam
            jam_segment_idx = random.randint(1, len(self.road_segments) - 2)
            jam_segment = self.road_segments[jam_segment_idx]
            
            # Only add jam to straight or highway segments
            if jam_segment['type'] in ['straight', 'highway']:
                # Add more vehicles close together
                num_new_vehicles = min(10, jam_segment['lanes'] * 3)
                
                # Create traffic jam in middle of segment
                jam_start = jam_segment['length'] * 0.3
                jam_end = jam_segment['length'] * 0.7
                
                for _ in range(num_new_vehicles):
                    vehicle = {
                        'distance': random.uniform(jam_start, jam_end),
                        'lane': random.randint(0, jam_segment['lanes'] - 1),
                        'speed': random.uniform(0.1, 0.4) * jam_segment['speed_limit'],  # Slow vehicles
                        'type': random.choice(['car', 'truck', 'car']),
                        'behavior': 'slow'  # All vehicles are moving slowly
                    }
                    jam_segment['traffic'].append(vehicle)
                    
                # Sort traffic by distance for easier processing
                jam_segment['traffic'].sort(key=lambda v: v['distance'])
                
    def randomize_traffic(self):
        """Periodically randomize traffic behavior to simulate realistic flow"""
        for segment in self.road_segments:
            for vehicle in segment.get('traffic', []):
                # 5% chance of a vehicle changing behavior
                if random.random() < 0.05:
                    vehicle['behavior'] = random.choice(['normal', 'slow', 'aggressive', 'lane_change'])
                    
                # Update speeds based on behavior
                if vehicle['behavior'] == 'slow':
                    vehicle['speed'] = random.uniform(0.5, 0.8) * segment['speed_limit']
                elif vehicle['behavior'] == 'aggressive':
                    vehicle['speed'] = random.uniform(1.1, 1.3) * segment['speed_limit']
                elif vehicle['behavior'] == 'normal':
                    vehicle['speed'] = random.uniform(0.8, 1.1) * segment['speed_limit']
                    
                # Lane changes
                if vehicle['behavior'] == 'lane_change' and random.random() < 0.2:
                    available_lanes = [i for i in range(segment['lanes']) if i != vehicle['lane']]
                    if available_lanes:
                        vehicle['lane'] = random.choice(available_lanes)
                        vehicle['behavior'] = 'normal'  # Reset after lane change
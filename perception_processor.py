#Perception Processor
import time
import numpy as np
import math
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from enum import Enum, auto
import cv2  
from process_manager import Message, MessageType, ResourceManager

# Define object types
class ObjectType(Enum):
    """Types of objects that can be detected"""
    VEHICLE = auto()
    PEDESTRIAN = auto()
    BICYCLE = auto()
    TRAFFIC_SIGN = auto()
    TRAFFIC_LIGHT = auto()
    OBSTACLE = auto()
    LANE_MARKING = auto()
    ROAD_EDGE = auto()
    UNKNOWN = auto()


class LaneType(Enum):
    """Types of lane markings"""
    SOLID_WHITE = auto()
    SOLID_YELLOW = auto()
    DASHED_WHITE = auto()
    DASHED_YELLOW = auto()
    DOUBLE_SOLID_YELLOW = auto()
    UNKNOWN = auto()


class TrafficLightState(Enum):
    """Possible states for traffic lights"""
    RED = auto()
    YELLOW = auto()
    GREEN = auto()
    UNKNOWN = auto()


@dataclass
class DetectedObject:
    """Base class for all detected objects"""
    id: int
    type: ObjectType
    distance: float  # meters
    confidence: float  # 0.0 to 1.0
    timestamp: float
    lateral_offset: float = 0.0  # meters from center
    relative_speed: float = 0.0  # m/s
    width: float = 0.0  # meters
    height: float = 0.0  # meters
    attributes: Dict[str, Any] = field(default_factory=dict)
    tracked_frames: int = 1
    
    # Fields for tracking
    last_position: Optional[Tuple[float, float]] = None
    history: List[Tuple[float, float, float]] = field(default_factory=list)  # (distance, lat_offset, timestamp)
    
    def update(self, new_detection):
        """Update this object with new detection data"""
        self.distance = new_detection.distance
        self.lateral_offset = new_detection.lateral_offset
        self.confidence = new_detection.confidence
        self.relative_speed = new_detection.relative_speed
        self.width = new_detection.width
        self.height = new_detection.height
        
        # Update tracking info
        self.tracked_frames += 1
        current_pos = (self.distance, self.lateral_offset)
        if self.last_position:
            # Calculate relative speed if not provided
            if self.relative_speed == 0.0 and new_detection.timestamp != self.timestamp:
                dt = new_detection.timestamp - self.timestamp
                dx = self.last_position[0] - current_pos[0]
                self.relative_speed = dx / dt
        
        self.last_position = current_pos
        self.history.append((self.distance, self.lateral_offset, new_detection.timestamp))
        self.timestamp = new_detection.timestamp
        
        # Trim history if too long
        if len(self.history) > 20:
            self.history = self.history[-20:]
            
    def predict_position(self, time_ahead: float) -> Tuple[float, float]:
        """Predict future position based on current trajectory"""
        if len(self.history) < 2:
            return (self.distance, self.lateral_offset)
            
        # Simple linear prediction
        if self.relative_speed != 0:
            future_distance = self.distance - (self.relative_speed * time_ahead)
        else:
            future_distance = self.distance
            
        # For lateral prediction, use last few positions to estimate trend
        if len(self.history) >= 3:
            lateral_changes = [h[1] - prev[1] for h, prev in zip(self.history[-3:], self.history[-4:-1])]
            avg_lateral_change = sum(lateral_changes) / len(lateral_changes)
            lateral_velocity = avg_lateral_change / (self.history[-1][2] - self.history[-3][2])
            future_lateral = self.lateral_offset + (lateral_velocity * time_ahead)
        else:
            future_lateral = self.lateral_offset
            
        return (future_distance, future_lateral)


@dataclass
class Vehicle(DetectedObject):
    """Detected vehicle information"""
    vehicle_type: str = "car"  # car, truck, bus, motorcycle
    
    def __post_init__(self):
        if self.type != ObjectType.VEHICLE:
            self.type = ObjectType.VEHICLE


@dataclass
class Pedestrian(DetectedObject):
    """Detected pedestrian information"""
    movement_direction: float = 0.0  # angle in radians
    
    def __post_init__(self):
        if self.type != ObjectType.PEDESTRIAN:
            self.type = ObjectType.PEDESTRIAN


@dataclass
class TrafficSign(DetectedObject):
    """Detected traffic sign information"""
    sign_type: str = "unknown"
    
    def __post_init__(self):
        if self.type != ObjectType.TRAFFIC_SIGN:
            self.type = ObjectType.TRAFFIC_SIGN


@dataclass
class TrafficLight(DetectedObject):
    """Detected traffic light information"""
    state: TrafficLightState = TrafficLightState.UNKNOWN
    
    def __post_init__(self):
        if self.type != ObjectType.TRAFFIC_LIGHT:
            self.type = ObjectType.TRAFFIC_LIGHT


@dataclass
class LaneMarking(DetectedObject):
    """Detected lane marking information"""
    lane_type: LaneType = LaneType.UNKNOWN
    curvature: float = 0.0
    
    def __post_init__(self):
        if self.type != ObjectType.LANE_MARKING:
            self.type = ObjectType.LANE_MARKING


@dataclass
class PerceptionFrame:
    """Complete frame of perception data"""
    timestamp: float
    objects: List[DetectedObject]
    lanes: List[LaneMarking]
    road_curvature: float = 0.0
    confidence: float = 1.0
    processing_time: float = 0.0


@dataclass
class Threat:
    """Representation of a detected threat"""
    type: str
    severity: float  # 0.0 to 1.0
    time_to_impact: float  # seconds, if applicable
    source_object: Optional[DetectedObject] = None
    confidence: float = 1.0


@dataclass
class PerceptionOutput:
    """Final output from perception system"""
    timestamp: float
    objects: List[DetectedObject]
    lanes: List[LaneMarking]
    threats: Dict[str, Threat]
    road_curvature: float = 0.0
    visibility_level: float = 1.0  # 0.0 to 1.0
    processing_time: float = 0.0


class ObjectTracker:
    """Tracks detected objects across multiple frames"""
    def __init__(self, max_distance_threshold: float = 5.0):
        self.tracked_objects: Dict[int, DetectedObject] = {}
        self.next_id = 1
        self.max_distance_threshold = max_distance_threshold
        
    def update(self, detections: List[DetectedObject]) -> List[DetectedObject]:
        """Update tracked objects with new detections"""
        # If empty detection list, age all current tracks
        if not detections:
            return list(self.tracked_objects.values())
            
        # Match detections to existing tracks
        matched_tracks = set()
        unmatched_detections = []
        
        for detection in detections:
            best_match = None
            best_distance = float('inf')
            
            # Find the closest matching track of the same type
            for obj_id, obj in self.tracked_objects.items():
                if obj.type != detection.type:
                    continue
                
                # Calculate distance in the detection space
                dist = math.sqrt((obj.distance - detection.distance)**2 + 
                                (obj.lateral_offset - detection.lateral_offset)**2)
                
                if dist < self.max_distance_threshold and dist < best_distance:
                    best_distance = dist
                    best_match = obj_id
            
            if best_match is not None:
                # Update existing track
                self.tracked_objects[best_match].update(detection)
                matched_tracks.add(best_match)
            else:
                # New track
                unmatched_detections.append(detection)
        
        # Process new tracks
        for detection in unmatched_detections:
            detection.id = self.next_id
            self.tracked_objects[self.next_id] = detection
            self.next_id += 1
        
        # Remove tracks that haven't been matched for a while
        all_ids = list(self.tracked_objects.keys())
        for obj_id in all_ids:
            if obj_id not in matched_tracks:
                # Could implement more sophisticated track deletion logic here
                pass  # For now we keep all tracks
        
        return list(self.tracked_objects.values())


class ThreatAnalyzer:
    """Analyzes perception data to detect threats"""
    def __init__(self, config: Dict):
        self.config = config
        self.safe_distance = config.get('safe_distance', 10)
        self.emergency_brake_distance = config.get('emergency_brake_distance', 5)
        self.lane_departure_threshold = config.get('max_lane_offset', 1.0)
        
    def analyze(self, objects: List[DetectedObject], lanes: List[LaneMarking], 
                vehicle_state: Dict) -> Dict[str, Threat]:
        """Analyze objects and lanes to detect threats"""
        threats = {}
        vehicle_speed = vehicle_state.get('speed', 0)  # km/h
        vehicle_speed_ms = vehicle_speed / 3.6  # m/s
        
        # Check for collision threats
        for obj in objects:
            if obj.type in [ObjectType.VEHICLE, ObjectType.PEDESTRIAN, ObjectType.OBSTACLE]:
                # Calculate time to collision
                if obj.relative_speed < 0:  # Object moving away
                    continue
                
                relative_speed = max(0.1, (vehicle_speed_ms + obj.relative_speed))
                ttc = obj.distance / relative_speed if relative_speed > 0 else float('inf')
                
                # Determine threat severity based on TTC
                if obj.distance < self.emergency_brake_distance:
                    # Imminent collision
                    threats['collision_risk'] = Threat(
                        type='collision_risk',
                        severity=1.0,
                        time_to_impact=ttc,
                        source_object=obj,
                        confidence=obj.confidence
                    )
                elif ttc < 3.0:  # Less than 3 seconds to collision
                    severity = 1.0 - (ttc / 3.0)
                    threats['collision_risk'] = Threat(
                        type='collision_risk',
                        severity=severity,
                        time_to_impact=ttc,
                        source_object=obj,
                        confidence=obj.confidence
                    )
                
        # Check for vehicles approaching at high speed
        for obj in objects:
            if obj.type == ObjectType.VEHICLE and obj.relative_speed > 10:  # Closing at > 10 m/s
                severity = min(1.0, obj.relative_speed / 30.0)  # Normalize
                threats['high_speed_approach'] = Threat(
                    type='high_speed_approach',
                    severity=severity,
                    time_to_impact=obj.distance / obj.relative_speed if obj.relative_speed > 0 else float('inf'),
                    source_object=obj,
                    confidence=obj.confidence
                )
                
        # Check for lane departure
        if lanes:
            # Find left and right lane markings
            left_lanes = [lane for lane in lanes if lane.lateral_offset < 0]
            right_lanes = [lane for lane in lanes if lane.lateral_offset > 0]
            
            if left_lanes and right_lanes:
                # Calculate lane center and width
                leftmost = min(left_lanes, key=lambda l: l.lateral_offset)
                rightmost = max(right_lanes, key=lambda l: l.lateral_offset)
                
                lane_center = (leftmost.lateral_offset + rightmost.lateral_offset) / 2
                lane_width = abs(rightmost.lateral_offset - leftmost.lateral_offset)
                
                # Check if vehicle is too close to lane edge
                vehicle_offset = vehicle_state.get('lane_offset', 0)
                edge_distance = min(
                    abs(vehicle_offset - leftmost.lateral_offset),
                    abs(vehicle_offset - rightmost.lateral_offset)
                )
                
                threshold = lane_width * 0.2  # 20% of lane width
                if edge_distance < threshold:
                    severity = 1.0 - (edge_distance / threshold)
                    threats['lane_departure'] = Threat(
                        type='lane_departure',
                        severity=severity,
                        time_to_impact=1.0,  # Assume 1 second
                        confidence=0.9
                    )
        
        return threats


class SensorFusion:
    """Fuses data from multiple sensors"""
    def __init__(self, config: Dict):
        self.config = config
        self.weights = {
            'camera': 0.6,
            'lidar': 0.3,
            'radar': 0.1
        }
        
    def fuse_detections(self, camera_objects: List[DetectedObject], 
                        lidar_objects: List[DetectedObject],
                        radar_objects: List[DetectedObject]) -> List[DetectedObject]:
        """Fuse detections from multiple sensors"""
        all_objects = []
        object_lookup = {}  # Key: (type, distance, lateral_offset) tuple
        
        # Process camera objects
        for obj in camera_objects:
            key = (obj.type, round(obj.distance, 1), round(obj.lateral_offset, 1))
            obj.confidence *= self.weights['camera']
            object_lookup[key] = obj
            all_objects.append(obj)
        
        # Process lidar objects - either update existing or add new
        for obj in lidar_objects:
            key = (obj.type, round(obj.distance, 1), round(obj.lateral_offset, 1))
            if key in object_lookup:
                # Update existing object
                existing = object_lookup[key]
                existing.confidence = max(existing.confidence, obj.confidence * self.weights['lidar'])
                
                # Lidar has better distance accuracy
                existing.distance = (existing.distance + obj.distance * 2) / 3
                
                if obj.width > 0:
                    existing.width = (existing.width + obj.width) / 2
                if obj.height > 0:
                    existing.height = (existing.height + obj.height) / 2
            else:
                # Add new object
                obj.confidence *= self.weights['lidar']
                object_lookup[key] = obj
                all_objects.append(obj)
        
        # Process radar objects - they're especially good at relative speed
        for obj in radar_objects:
            key = (obj.type, round(obj.distance, 1), round(obj.lateral_offset, 1))
            if key in object_lookup:
                # Update existing object
                existing = object_lookup[key]
                existing.confidence = max(existing.confidence, obj.confidence * self.weights['radar'])
                
                # Radar has better speed accuracy
                existing.relative_speed = obj.relative_speed
            else:
                # Add new object
                obj.confidence *= self.weights['radar']
                object_lookup[key] = obj
                all_objects.append(obj)
        
        return all_objects


class AdvancedPerceptionProcessor:
    """Advanced perception processing system for ADAS"""
    def __init__(self, config: Dict):
        self.config = config
        self.tracker = ObjectTracker()
        self.threat_analyzer = ThreatAnalyzer(config)
        self.sensor_fusion = SensorFusion(config)
        self.last_frame: Optional[PerceptionFrame] = None
        self.frame_count = 0
        
        # Performance monitoring
        self.processing_times = []
        
    def extract_camera_detections(self, camera_data) -> List[DetectedObject]:
        """Extract object detections from camera data"""
        objects = []
        
        # Process the objects array
        for obj in camera_data.objects:
            # Convert camera object structure to our DetectedObject format
            object_type = ObjectType.UNKNOWN
            if obj.get('type') == 'car' or obj.get('type') == 'truck':
                object_type = ObjectType.VEHICLE
                new_obj = Vehicle(
                    id=-1,  # Will be assigned by tracker
                    type=object_type,
                    distance=obj.get('distance', 0),
                    confidence=obj.get('confidence', 0.8),
                    timestamp=camera_data.timestamp,
                    lateral_offset=obj.get('lateral_offset', 0),
                    vehicle_type=obj.get('type', 'car')
                )
                objects.append(new_obj)
            elif obj.get('type') == 'pedestrian':
                object_type = ObjectType.PEDESTRIAN
                new_obj = Pedestrian(
                    id=-1,
                    type=object_type,
                    distance=obj.get('distance', 0),
                    confidence=obj.get('confidence', 0.8),
                    timestamp=camera_data.timestamp,
                    lateral_offset=obj.get('lateral_offset', 0)
                )
                objects.append(new_obj)
            elif obj.get('type') == 'obstacle':
                object_type = ObjectType.OBSTACLE
                new_obj = DetectedObject(
                    id=-1,
                    type=object_type,
                    distance=obj.get('distance', 0),
                    confidence=obj.get('confidence', 0.9),
                    timestamp=camera_data.timestamp,
                    lateral_offset=obj.get('lateral_offset', 0)
                )
                objects.append(new_obj)
        
        # Process lane data
        for lane in camera_data.lanes:
            lane_type = LaneType.UNKNOWN
            if lane.get('type') == 'left' or lane.get('type') == 'right':
                new_lane = LaneMarking(
                    id=-1,
                    type=ObjectType.LANE_MARKING,
                    distance=50,  # Assume lanes extend to 50m
                    confidence=0.9,
                    timestamp=camera_data.timestamp,
                    lateral_offset=lane.get('offset', 0),
                    lane_type=lane_type,
                    curvature=lane.get('curvature', 0)
                )
                objects.append(new_lane)
        
        return objects
    
    def extract_lidar_detections(self, lidar_data) -> List[DetectedObject]:
        """Extract object detections from lidar data"""
        objects = []
        
        # Get closest object
        if hasattr(lidar_data, 'closest_object') and lidar_data.closest_object:
            if lidar_data.closest_object['distance'] < float('inf'):
                new_obj = DetectedObject(
                    id=-1,
                    type=ObjectType.OBSTACLE,
                    distance=lidar_data.closest_object['distance'],
                    confidence=0.95,  # Lidar is very accurate for distance
                    timestamp=lidar_data.timestamp,
                    lateral_offset=0  # Assume dead ahead if not specified
                )
                objects.append(new_obj)
        
        # Process point cloud for additional detections
        if hasattr(lidar_data, 'point_cloud') and lidar_data.point_cloud is not None:
            # In a real system, we'd cluster the point cloud and extract objects
            # Here we'll just simulate it with a simple algorithm
            
            # This is a simplified placeholder for actual point cloud clustering
            try:
                points = lidar_data.point_cloud
                
                if len(points) > 0:
                    # Group points by distance buckets
                    distance_buckets = {}
                    for point in points:
                        if len(point) >= 3:  # Ensure point has enough dimensions
                            x, y, z = point[0], point[1], point[2]
                            distance = math.sqrt(x*x + y*y)
                            bucket = int(distance / 5) * 5  # 5-meter buckets
                            
                            if bucket not in distance_buckets:
                                distance_buckets[bucket] = []
                            distance_buckets[bucket].append((x, y, z))
                    
                    # Create objects from clusters
                    for distance, cluster_points in distance_buckets.items():
                        if len(cluster_points) >= 5:  # Minimum points for a cluster
                            # Calculate cluster center
                            center_x = sum(p[0] for p in cluster_points) / len(cluster_points)
                            center_y = sum(p[1] for p in cluster_points) / len(cluster_points)
                            
                            lateral_offset = center_x
                            distance = center_y if center_y > 0 else distance
                            
                            # Estimate size
                            min_x = min(p[0] for p in cluster_points)
                            max_x = max(p[0] for p in cluster_points)
                            min_y = min(p[1] for p in cluster_points)
                            max_y = max(p[1] for p in cluster_points)
                            
                            width = max_x - min_x
                            length = max_y - min_y
                            
                            if width > 0.5 and length > 0.5:  # Minimum size threshold
                                # Create object
                                obj_type = ObjectType.VEHICLE if width > 1.5 else ObjectType.OBSTACLE
                                new_obj = DetectedObject(
                                    id=-1,
                                    type=obj_type,
                                    distance=distance,
                                    confidence=0.85,
                                    timestamp=lidar_data.timestamp,
                                    lateral_offset=lateral_offset,
                                    width=width,
                                    height=1.5  # Assume height
                                )
                                objects.append(new_obj)
            except Exception as e:
                print(f"Error processing lidar point cloud: {e}")
        
        return objects
    
    def extract_radar_detections(self, radar_data) -> List[DetectedObject]:
        """Extract object detections from radar data"""
        objects = []
        
        # Process radar objects
        if hasattr(radar_data, 'objects'):
            for obj in radar_data.objects:
                # Radar is especially good at detecting moving objects
                new_obj = DetectedObject(
                    id=-1,
                    type=ObjectType.VEHICLE,  # Assume vehicles for radar
                    distance=obj.get('distance', 0),
                    confidence=obj.get('confidence', 0.7),
                    timestamp=radar_data.timestamp,
                    lateral_offset=obj.get('angle', 0) * obj.get('distance', 0) / 10,  # Convert angle to lateral offset
                    relative_speed=obj.get('relative_speed', 0)
                )
                objects.append(new_obj)
        
        # Process closest object if available
        if hasattr(radar_data, 'closest_object') and radar_data.closest_object:
            if radar_data.closest_object['distance'] < float('inf'):
                # Add the closest object
                new_obj = DetectedObject(
                    id=-1,
                    type=ObjectType.VEHICLE,
                    distance=radar_data.closest_object['distance'],
                    confidence=0.9,
                    timestamp=radar_data.timestamp,
                    lateral_offset=0,  # Assume dead ahead
                    relative_speed=radar_data.closest_object.get('relative_speed', 0)
                )
                objects.append(new_obj)
        
        return objects
            
    def process(self, camera_data, lidar_data, radar_data, vehicle_state) -> PerceptionOutput:
        """Process sensor data into a perception output"""
        start_time = time.time()
        
        # Step 1: Extract detections from each sensor
        camera_objects = self.extract_camera_detections(camera_data)
        lidar_objects = self.extract_lidar_detections(lidar_data)
        radar_objects = self.extract_radar_detections(radar_data)
        
        # Step 2: Fuse detections from multiple sensors
        fused_objects = self.sensor_fusion.fuse_detections(
            camera_objects, lidar_objects, radar_objects
        )
        
        # Step 3: Track objects across frames
        tracked_objects = self.tracker.update(fused_objects)
        
        # Step 4: Separate lane markings from other objects
        lanes = [obj for obj in tracked_objects if obj.type == ObjectType.LANE_MARKING]
        objects = [obj for obj in tracked_objects if obj.type != ObjectType.LANE_MARKING]
        
        # Step 5: Calculate road curvature
        road_curvature = 0.0
        if camera_data and hasattr(camera_data, 'lanes'):
            lane_curvatures = [lane.get('curvature', 0) for lane in camera_data.lanes if 'curvature' in lane]
            if lane_curvatures:
                road_curvature = sum(lane_curvatures) / len(lane_curvatures)
        
        # Step 6: Analyze threats
        threats = self.threat_analyzer.analyze(objects, lanes, vehicle_state)
        
        # Step 7: Create perception output
        processing_time = time.time() - start_time
        self.processing_times.append(processing_time)
        
        # Calculate average processing time
        if len(self.processing_times) > 100:
            self.processing_times = self.processing_times[-100:]
        avg_processing_time = sum(self.processing_times) / len(self.processing_times)
        
        self.frame_count += 1
        
        perception_output = PerceptionOutput(
            timestamp=camera_data.timestamp,
            objects=objects,
            lanes=lanes,
            threats=threats,
            road_curvature=road_curvature,
            visibility_level=0.9,  # Could be calculated based on sensor confidence
            processing_time=processing_time
        )
        
        # Create/update frame
        self.last_frame = PerceptionFrame(
            timestamp=camera_data.timestamp,
            objects=objects,
            lanes=lanes,
            road_curvature=road_curvature,
            confidence=0.9,
            processing_time=processing_time
        )
        
        return perception_output
        
    def get_metrics(self) -> Dict:
        """Get performance metrics of the perception system"""
        if not self.processing_times:
            return {
                "avg_processing_time": 0,
                "max_processing_time": 0,
                "min_processing_time": 0,
                "frame_count": 0
            }
            
        return {
            "avg_processing_time": sum(self.processing_times) / len(self.processing_times),
            "max_processing_time": max(self.processing_times),
            "min_processing_time": min(self.processing_times),
            "frame_count": self.frame_count
        }


class AsyncPerceptionProcessor:
    """Asynchronous version of perception processor for use with process manager"""
    def __init__(self, config: Dict, process_manager, resource_manager: ResourceManager = None):
        self.config = config
        self.processor = AdvancedPerceptionProcessor(config)
        self.process_manager = process_manager
        self.resource_manager = resource_manager
        self.last_output = None
        
        # Initialize message broker subscriptions
        if hasattr(process_manager, 'message_broker'):
            broker = process_manager.message_broker
            broker.subscribe("sensor_data", "perception")
            broker.subscribe("system", "perception")
        
    def process_sensor_data(self, camera_data, lidar_data, radar_data, vehicle_state):
        """Process sensor data and send results to planning"""
        try:
            # Run perception processing
            perception_output = self.processor.process(
                camera_data, lidar_data, radar_data, vehicle_state
            )
            self.last_output = perception_output
            
            # Send output message
            if hasattr(self.process_manager, 'message_broker'):
                broker = self.process_manager.message_broker
                message = Message(
                    type=MessageType.DATA,
                    sender="perception",
                    receiver="planning",
                    content=perception_output
                )
                broker.send_message(message)
                
            return perception_output
            
        except Exception as e:
            print(f"Error in perception processing: {e}")
            
            # Report fault
            if hasattr(self.process_manager, 'fault_monitor'):
                from process_manager import FaultType, FaultEvent
                
                fault = FaultEvent(
                    type=FaultType.EXECUTION_ERROR,
                    source="perception_processor",
                    timestamp=time.time(),
                    details={"error": str(e)},
                    severity=3
                )
                self.process_manager.fault_monitor.report_fault(fault)
                
            return None
            
    def run_cycle(self):
        """Run one cycle of perception processing"""
        # Check for incoming messages
        if hasattr(self.process_manager, 'message_broker'):
            broker = self.process_manager.message_broker
            
            # Check for sensor data
            message = broker.receive_message("sensor_data", timeout=0)
            if message and message.type == MessageType.DATA:
                sensor_data = message.content
                
                # Extract individual sensor data
                camera_data = sensor_data.get('camera')
                lidar_data = sensor_data.get('lidar')
                radar_data = sensor_data.get('radar')
                vehicle_state = sensor_data.get('vehicle_state', {})
                
                # Process data
                self.process_sensor_data(camera_data, lidar_data, radar_data, vehicle_state)
                
            # Check for system messages
            message = broker.receive_message("system", timeout=0)
            if message:
                # Handle system commands
                pass
    
    def get_metrics(self) -> Dict:
        """Get performance metrics"""
        if self.processor:
            return self.processor.get_metrics()
        return {}
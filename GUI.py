111
import sys
import time
import random
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                            QLabel, QPushButton, QTextEdit, QProgressBar, QGroupBox, QGridLayout,
                            QSlider, QComboBox)
from PyQt5.QtCore import QTimer, Qt, QRect
from PyQt5.QtGui import QPainter, QColor, QPen, QBrush, QPainterPath
from sensor_camera import CameraSimulator
from sensor_lidar import LidarSimulator
from Scenario_generator import ScenarioGenerator
from config import SIMULATION_CONFIG
from Vehicle_State import VehicleState
from planning_module import PathPlanner
from controller import VehicleController
from sensor_radar import RadarSimulator


class ADASVisualizer(QWidget):
    """Widget for visualizing the ADAS simulation state"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(700, 300)
        
        # Colors
        self.lane_color = QColor(255, 255, 255)
        self.road_color = QColor(80, 80, 80)
        self.vehicle_color = QColor(30, 144, 255)  # Dodger blue
        self.obstacle_color = QColor(255, 0, 0)
        
        # Simulation state
        self.lane_offset = 0
        self.road_curvature = 0
        self.obstacle_distance = float('inf')
        self.vehicle_speed = 0
        self.steering_angle = 0
        self.throttle = 0
        self.brake = 0
        
        # Road variables
        self.road_type = "straight"
        self.num_lanes = 2
        self.lane_width = 3.5  # meters
        self.next_turn = None
        
        # Traffic
        self.traffic_vehicles = []
        
    def set_state(self, vehicle_state, road_segment, obstacle_dist, control, nearby_vehicles=None):
        """Update the visualization state"""
        self.lane_offset = vehicle_state.lane_offset
        self.vehicle_speed = vehicle_state.speed
        
        self.road_type = road_segment['type']
        self.num_lanes = road_segment['lanes']
        
        # Set curvature based on road type
        if self.road_type == 'curve_left':
            self.road_curvature = -0.03
        elif self.road_type == 'curve_right':
            self.road_curvature = 0.03
        elif self.road_type == 'intersection' and 'turn' in road_segment:
            if road_segment['turn'] == 'left':
                self.road_curvature = -0.05
            elif road_segment['turn'] == 'right':
                self.road_curvature = 0.05
        else:
            self.road_curvature = 0
        
        # Get next segment info for turns
        if 'next_segment' in road_segment and 'type' in road_segment['next_segment']:
            if road_segment['next_segment']['type'] == 'intersection':
                self.next_turn = road_segment['next_segment'].get('turn')
        else:
            self.next_turn = None
        
        # Other vehicle state
        self.obstacle_distance = obstacle_dist
        self.steering_angle = control.steering_angle if hasattr(control, 'steering_angle') else 0
        self.throttle = control.throttle if hasattr(control, 'throttle') else 0
        self.brake = control.brake if hasattr(control, 'brake') else 0
        
        # Update traffic
        self.traffic_vehicles = []
        if nearby_vehicles:
            # Add vehicle in front
            front_dist = nearby_vehicles['front']['distance']
            if front_dist < 100:  # Only show vehicles within 100m
                self.traffic_vehicles.append({
                    'distance': front_dist,
                    'lane_offset': self.lane_offset,  # Same lane
                    'type': 'car'
                })
            
            # Add left lane vehicle
            left_dist = nearby_vehicles['left']['distance']
            if left_dist < 30 and left_dist > -30:  # Show vehicles within +/- 30m
                self.traffic_vehicles.append({
                    'distance': left_dist,
                    'lane_offset': self.lane_offset - self.lane_width,  # Left lane
                    'type': 'car'
                })
                
            # Add right lane vehicle
            right_dist = nearby_vehicles['right']['distance']
            if right_dist < 30 and right_dist > -30:  # Show vehicles within +/- 30m
                self.traffic_vehicles.append({
                    'distance': right_dist,
                    'lane_offset': self.lane_offset + self.lane_width,  # Right lane
                    'type': 'car'
                })
        
        # Force redraw
        self.update()
        
    def paintEvent(self, event):
        """Draw the road and vehicle visualization"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        # Get widget dimensions
        width = self.width()
        height = self.height()
        
        # Fill background (sky)
        painter.fillRect(0, 0, width, height, QColor(135, 206, 235))
        
        # Road parameters
        road_width = min(width * 0.8, 600)  # Road takes 80% of width or max 600px
        road_top = height * 0.3  # Starting at 30% from top
        road_bottom = height * 0.9  # Ending at 90% from top
        road_height = road_bottom - road_top
        road_center_x = width / 2
        
        # Fill ground (grass) extending outwards from the horizon (road_top)
        painter.fillRect(0, int(road_top), width, int(height - road_top), QColor(34, 139, 34))
        
        # Apply perspective transformation
        horizon_y = height * 0.2  # Horizon at 20% from top
        
        # Draw road background
        road_path = QPainterPath()
        
        # Start at bottom corners
        bottom_left_x = road_center_x - road_width / 2
        bottom_right_x = road_center_x + road_width / 2
        
        # Calculate top corners (narrower due to perspective)
        perspective_factor = 0.3  # How much the road narrows
        top_width = road_width * perspective_factor
        top_left_x = road_center_x - top_width / 2
        top_right_x = road_center_x + top_width / 2
        
        # Apply curvature - shift the road center
        curvature_shift = self.road_curvature * road_width / 2
        top_left_x += curvature_shift
        top_right_x += curvature_shift
        
        # Define road polygon
        road_path.moveTo(bottom_left_x, road_bottom)
        road_path.lineTo(bottom_right_x, road_bottom)
        road_path.lineTo(top_right_x, road_top)
        road_path.lineTo(top_left_x, road_top)
        road_path.closeSubpath()
        
        # Draw road
        painter.fillPath(road_path, self.road_color)
        
        # Draw lane markers
        lane_width_pixels = road_width / (self.num_lanes)
        
        # Calculate lane offsets
        lane_offset_meters = self.lane_offset
        lane_offset_normalized = lane_offset_meters / (self.lane_width * self.num_lanes)
        lane_offset_pixels = lane_offset_normalized * road_width
        
        # Draw each lane divider
        for lane in range(1, self.num_lanes):
            lane_position = lane / self.num_lanes
            
            # Apply lane offset and curvature
            lane_x_bottom = road_center_x - road_width/2 + lane_position * road_width - lane_offset_pixels
            lane_x_top = road_center_x - top_width/2 + lane_position * top_width - lane_offset_pixels * perspective_factor + curvature_shift
            
            # Draw dashed lane line
            pen = QPen(self.lane_color, 2, Qt.DashLine)
            painter.setPen(pen)
            
            lane_path = QPainterPath()
            lane_path.moveTo(lane_x_bottom, road_bottom)
            lane_path.lineTo(lane_x_top, road_top)
            painter.drawPath(lane_path)
        
        # Draw road edges (solid lines)
        pen = QPen(self.lane_color, 3, Qt.SolidLine)
        painter.setPen(pen)
        
        # Left edge
        left_edge = QPainterPath()
        left_edge.moveTo(bottom_left_x, road_bottom)
        left_edge.lineTo(top_left_x, road_top)
        painter.drawPath(left_edge)
        
        # Right edge
        right_edge = QPainterPath()
        right_edge.moveTo(bottom_right_x, road_bottom)
        right_edge.lineTo(top_right_x, road_top)
        painter.drawPath(right_edge)
        
        # Draw traffic vehicles
        for vehicle in self.traffic_vehicles:
            # Skip if too far or behind us
            if vehicle['distance'] <= 0 or vehicle['distance'] > 100:
                continue
                
            # Calculate position based on distance and lane
            distance_factor = 1 - vehicle['distance'] / 100  # 0 at horizon, 1 at bottom
            vehicle_y = road_top + distance_factor * road_height
            
            # Apply lane offset
            lane_offset_normalized = vehicle['lane_offset'] / (self.lane_width * self.num_lanes)
            lane_offset_pixels = lane_offset_normalized * road_width
            
            # Adjust for perspective
            perspective_width = road_width * (perspective_factor + (1 - perspective_factor) * distance_factor)
            lane_x = road_center_x - lane_offset_pixels * (perspective_factor + (1 - perspective_factor) * distance_factor)
            
            # Add curvature effect
            lane_x += curvature_shift * (1 - distance_factor)
            
            # Vehicle size based on distance
            vehicle_width = max(10, 40 * distance_factor)
            vehicle_height = max(5, 20 * distance_factor)
            
            # Draw the vehicle
            painter.setBrush(QColor(200, 0, 0))  # Red for other vehicles
            painter.setPen(Qt.NoPen)
            painter.drawRect(int(lane_x - vehicle_width/2), int(vehicle_y - vehicle_height/2), 
                            int(vehicle_width), int(vehicle_height))
        
        # Draw the main vehicle (ego vehicle)
        vehicle_width = 40
        vehicle_height = 20
        vehicle_y = road_bottom - vehicle_height - 10  # 10px margin from bottom
        
        # Calculate vehicle x position based on lane offset
        lane_offset_normalized = self.lane_offset / (self.lane_width * self.num_lanes)
        lane_offset_pixels = lane_offset_normalized * road_width
        vehicle_x = road_center_x - lane_offset_pixels
        
        # Draw vehicle body
        painter.setBrush(self.vehicle_color)
        painter.setPen(QPen(QColor(0, 0, 0), 1))
        painter.drawRect(int(vehicle_x - vehicle_width/2), int(vehicle_y - vehicle_height/2), 
                         int(vehicle_width), int(vehicle_height))
        
        # Show steering angle on vehicle
        steering_indicator_width = 20 * abs(self.steering_angle)
        steering_x = vehicle_x + (steering_indicator_width if self.steering_angle < 0 else -steering_indicator_width)
        
        painter.setPen(QPen(QColor(255, 0, 0), 2))
        painter.drawLine(int(vehicle_x), int(vehicle_y), int(steering_x), int(vehicle_y - 10))
        
        # Draw obstacle if present
        if self.obstacle_distance < 100:
            # Calculate position based on distance
            distance_factor = 1 - self.obstacle_distance / 100  # 0 at horizon, 1 at bottom
            obstacle_y = road_top + distance_factor * road_height
            
            # Use same x as vehicle (same lane)
            obstacle_x = road_center_x - lane_offset_pixels * (perspective_factor + (1 - perspective_factor) * distance_factor)
            
            # Add curvature effect
            obstacle_x += curvature_shift * (1 - distance_factor)
            
            # Obstacle size based on distance
            obstacle_size = max(5, 30 * distance_factor)
            
            # Draw the obstacle
            painter.setBrush(self.obstacle_color)
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(int(obstacle_x - obstacle_size/2), int(obstacle_y - obstacle_size/2), 
                               int(obstacle_size), int(obstacle_size))
        
        # Show road type text
        painter.setPen(Qt.white)
        font = painter.font()
        font.setPixelSize(16)
        painter.setFont(font)
        
        road_text = f"{self.road_type.upper().replace('_', ' ')}"
        if self.next_turn:
            road_text += f" (Next: {self.next_turn.upper()} turn)"
        
        painter.drawText(QRect(0, 10, width, 30), Qt.AlignCenter, road_text)
        
        # Done painting
        painter.end()


class ADASGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Enhanced ADAS Simulation")
        self.setGeometry(100, 100, 1000, 700)
        
        # Apply Modern Dark Theme
        self.setStyleSheet("""
            QMainWindow {
                background-color: #2b2b2b;
                color: #ffffff;
            }
            QGroupBox {
                font-weight: bold;
                border: 1px solid #444;
                border-radius: 6px;
                margin-top: 10px;
                background-color: #333333;
                color: #ffffff;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top center;
                padding: 0 5px;
                color: #4da6ff;
            }
            QLabel {
                color: #e0e0e0;
                font-size: 13px;
                padding: 5px;
            }
            QPushButton {
                background-color: #007acc;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #0098ff;
            }
            QPushButton:disabled {
                background-color: #555555;
                color: #888888;
            }
            QTextEdit {
                background-color: #1e1e1e;
                color: #4da6ff;
                border: 1px solid #444;
                border-radius: 4px;
                font-family: Consolas, monospace;
            }
            QProgressBar {
                border: 1px solid #444;
                border-radius: 4px;
                text-align: center;
                background-color: #1e1e1e;
                color: white;
            }
            QProgressBar::chunk {
                background-color: #007acc;
                width: 10px;
            }
        """)
        
        # Simulation parameters
        self.duration = 60  # seconds
        self.cycle_time = 100  # milliseconds
        self.elapsed_time = 0
        
        # Initialize components
        self.config = SIMULATION_CONFIG.copy()
        self.vehicle = VehicleState()
        self.vehicle.speed = self.config.get('default_speed', 50)
        self.scenario = ScenarioGenerator(self.config)
        self.camera = CameraSimulator(self.config)
        self.lidar = LidarSimulator(self.config)
        self.radar = RadarSimulator(self.config)
        self.planner = PathPlanner(self.config)
        self.controller = VehicleController(self.config)
        
        # Simulation state
        self.running = False
        self.obstacle_distance = float('inf')
        self.current_lane = 1
        self.last_position = 0.0
        self.last_update_time = time.time()
        self.previous_segment_idx = 0
        
        # Setup UI
        self.init_ui()
        
        # Simulation timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.run_cycle)
        
    def init_ui(self):
        # Main layout
        main_layout = QVBoxLayout()
        
        # Add visualization widget
        self.visualizer = ADASVisualizer()
        main_layout.addWidget(self.visualizer)
        
        # Dashboard layout
        dashboard = QGroupBox("Dashboard")
        dashboard_layout = QGridLayout()
        
        # Vehicle indicators
        self.speed_label = QLabel(f"Speed: {self.vehicle.speed:.1f} km/h")
        self.position_label = QLabel("Position: 0.0 m")
        self.lane_label = QLabel("Lane Position: Center")
        self.segment_label = QLabel("Road Segment: Starting")
        
        # Control indicators
        self.throttle_label = QLabel("Throttle: 0.0")
        self.brake_label = QLabel("Brake: --")
        self.steering_label = QLabel("Steering: 0.0")
        
        # Add to dashboard
        dashboard_layout.addWidget(self.speed_label, 0, 0)
        dashboard_layout.addWidget(self.position_label, 0, 1)
        dashboard_layout.addWidget(self.lane_label, 1, 0)
        dashboard_layout.addWidget(self.segment_label, 1, 1)
        dashboard_layout.addWidget(self.throttle_label, 0, 2)
        dashboard_layout.addWidget(self.brake_label, 1, 2)
        dashboard_layout.addWidget(self.steering_label, 0, 3)
        
        dashboard.setLayout(dashboard_layout)
        main_layout.addWidget(dashboard)
        
        # Controls section
        controls = QGroupBox("Simulation Controls")
        controls_layout = QHBoxLayout()
        
        # Progress bar
        self.progress = QProgressBar()
        self.progress.setMaximum(self.duration * 1000)  # Convert to milliseconds
        controls_layout.addWidget(self.progress)
        
        # Time label
        self.time_label = QLabel(f"Time: 0.0s / {self.duration}.0s")
        controls_layout.addWidget(self.time_label)
        
        # Control buttons
        self.start_btn = QPushButton("Start Simulation")
        self.start_btn.clicked.connect(self.start_simulation)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop_simulation)
        self.stop_btn.setEnabled(False)
        
        controls_layout.addWidget(self.start_btn)
        controls_layout.addWidget(self.stop_btn)
        
        controls.setLayout(controls_layout)
        main_layout.addWidget(controls)
        
        # Log section
        log_group = QGroupBox("Event Log")
        log_layout = QVBoxLayout()
        
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        log_layout.addWidget(self.log)
        
        log_group.setLayout(log_layout)
        main_layout.addWidget(log_group)
        
        # Set the main layout
        central_widget = QWidget()
        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)
        
    def start_simulation(self):
        self.log.append("🚗 Starting ADAS simulation...")
        self.elapsed_time = 0
        self.progress.setValue(0)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        
        # Reset simulation state
        self.last_position = 0.0
        self.last_update_time = time.time()
        self.vehicle.position = 0.0
        self.vehicle.speed = self.config.get('default_speed', 50)
        self.vehicle.lane_offset = 0.0
        self.obstacle_distance = float('inf')
        self.current_lane = 1
        self.previous_segment_idx = 0
        
        # Reset scenario
        self.scenario = ScenarioGenerator(self.config)
        
        # Initialize the vehicle's speed based on the first segment
        self._update_vehicle_speed()
        
        # Start timer
        self.timer.start(self.cycle_time)
        
    def stop_simulation(self):
        self.timer.stop()
        self.log.append("🛑 Simulation stopped")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        
    def _update_vehicle_speed(self):
        """Update vehicle speed based on current road segment's speed limit"""
        current_segment = self.scenario.get_current_segment()
        target_speed = self.scenario.get_target_speed(
            current_segment, obstacles_present=(self.obstacle_distance < 50)
        )
        
        # Only update if the current speed is significantly different from target
        if abs(self.vehicle.speed - target_speed) > 5:
            self.log.append(f"🚗 Adjusting speed to match {current_segment['type']} - "
                           f"Speed Limit: {current_segment['speed_limit']} km/h")
            self.vehicle.speed = target_speed
            
    def run_cycle(self):
        # Update simulation time
        current_time = time.time()
        cycle_elapsed = (current_time - self.last_update_time)
        self.last_update_time = current_time
        self.elapsed_time += self.cycle_time / 1000
        
        # Update progress bar and time label
        self.progress.setValue(int(self.elapsed_time * 1000))
        self.time_label.setText(f"Time: {self.elapsed_time:.1f}s / {self.duration:.1f}s")
        
        # Calculate position change
        position_change = self.vehicle.speed / 3.6 * cycle_elapsed
        self.vehicle.position += position_change
        
        # Update road scenario
        current_segment = self.scenario.update_position(self.vehicle.position, self.last_position)
        self.last_position = self.vehicle.position
        
        # Check if we've moved to a new segment and update speed accordingly
        if self.scenario.current_segment_idx != self.previous_segment_idx:
            self.log.append(f"🛣️ Entered new road segment: {current_segment['type']} with speed limit {current_segment['speed_limit']} km/h")
            self._update_vehicle_speed()
            self.previous_segment_idx = self.scenario.current_segment_idx
        
        # Get road information
        base_curvature = self.scenario.get_road_curvature(current_segment)
        current_lane_offset, target_lane_offset = self.scenario.get_lane_targets(
            current_segment, self.current_lane
        )
        
        # Gradually move toward target lane
        lane_change_speed = 0.2  # meters per cycle
        if abs(self.vehicle.lane_offset - target_lane_offset) > 0.1:
            if self.vehicle.lane_offset < target_lane_offset:
                self.vehicle.lane_offset += min(lane_change_speed, target_lane_offset - self.vehicle.lane_offset)
            else:
                self.vehicle.lane_offset -= min(lane_change_speed, self.vehicle.lane_offset - target_lane_offset)
                
            # Update current lane if we've completed a lane change
            lane_width = self.config.get('lane_width', 3.5)
            self.current_lane = round((self.vehicle.lane_offset + (current_segment['lanes'] - 1) * lane_width / 2) / lane_width)
            self.current_lane = max(0, min(current_segment['lanes'] - 1, self.current_lane))
            
            # Log lane changes
            self.log.append(f"🚗 Changing to lane {self.current_lane + 1}")
        
        # Get information about nearby vehicles
        nearby_vehicles = self.scenario.get_nearby_vehicles(
            current_segment, self.vehicle.position, self.current_lane
        )
        
        # Update obstacle distance based on vehicles in front
        if nearby_vehicles['front']['distance'] < float('inf'):
            self.obstacle_distance = nearby_vehicles['front']['distance']
            # Log when we first detect a vehicle
            if nearby_vehicles['front']['distance'] < 30:
                self.log.append(f"⚠️ Vehicle ahead: {nearby_vehicles['front']['distance']:.1f}m")
        else:
            # Random obstacle (less common)
            if self.obstacle_distance == float('inf') and random.random() < 0.01:
                self.obstacle_distance = random.uniform(30, 100)
                self.log.append(f"⚠️ Obstacle detected at {self.obstacle_distance:.1f}m")
            elif self.obstacle_distance < 5:
                self.obstacle_distance = float('inf')
                self.log.append("✅ Obstacle cleared")
        
        # Set target speed based on segment and obstacles
        target_speed = self.scenario.get_target_speed(
            current_segment, obstacles_present=(self.obstacle_distance < 50)
        )
        
        # Get sensor data
        camera_data = self.camera.capture(
            lane_offset=self.vehicle.lane_offset,
            road_curvature=base_curvature,
            obstacle_distance=self.obstacle_distance
        )

        lidar_data = self.lidar.scan(
            closest_object=max(0, self.obstacle_distance)
        )

        radar_data = self.radar.sense(
            relative_speed=-self.vehicle.speed * 0.8
        )
        
        # Create dummy perception data
        dummy_threats = {
            'collision_risk': self.obstacle_distance < self.config.get('safe_distance', 15),
            'high_speed_approach': self.vehicle.speed > self.config.get('high_speed_threshold', 80) 
                                  and self.obstacle_distance < 30,
            'lane_departure': abs(self.vehicle.lane_offset) > current_segment['lanes'] * 1.7,
        }
        
        class DummyPerception:
            def __init__(self, threats, camera_data):
                self.threats = threats
                self.lane_info = camera_data.lanes
                
        perception = DummyPerception(dummy_threats, camera_data)
        
        # Generate plan
        plan = self.planner.plan(perception, self.vehicle)
        plan.suggested_speed = target_speed  # Override with scenario-based speed
        
        # Get control commands
        control = self.controller.execute(plan)
        
        # Apply physics to vehicle speed
        speed_change = (control.throttle * 10 - control.brake * 20) * cycle_elapsed
        self.vehicle.speed = max(0, min(self.config['max_speed'], self.vehicle.speed + speed_change))
        
        # Update dashboard
        self.speed_label.setText(f"Speed: {self.vehicle.speed:.1f} km/h")
        self.position_label.setText(f"Position: {self.vehicle.position:.1f} m")
        self.lane_label.setText(f"Lane: {self.current_lane + 1}/{current_segment['lanes']} | Offset: {self.vehicle.lane_offset:.2f}m")
        self.segment_label.setText(f"Road: {current_segment['type'].upper().replace('_', ' ')} | Speed Limit: {current_segment['speed_limit']} km/h")
        
        self.throttle_label.setText(f"Throttle: {control.throttle:.2f}")
        self.brake_label.setText(f"Brake: {'ON' if control.brake > 0 else '--'}")
        self.steering_label.setText(f"Steering: {control.steering_angle:.2f}")
        
        # Log events
        if perception.threats['collision_risk']:
            self.log.append("🚨 COLLISION WARNING! Emergency braking")
        elif perception.threats['high_speed_approach']:
            self.log.append("⚠️ FAST APPROACHING VEHICLE! Reducing speed")
        elif perception.threats['lane_departure']:
            self.log.append("⚠️ LANE DEPARTURE DETECTED")
        
        # Update visualization
        self.visualizer.set_state(self.vehicle, current_segment, self.obstacle_distance, control, nearby_vehicles)
        
        # Add next segment info for visualizer
        if 'next_segment' not in current_segment and len(self.scenario.road_segments) > self.scenario.current_segment_idx + 1:
            current_segment['next_segment'] = self.scenario.road_segments[self.scenario.current_segment_idx + 1]
        
        # Check for end of simulation
        if self.elapsed_time >= self.duration:
            self.stop_simulation()
            self.log.append("✅ Simulation completed successfully")
            
            # Show summary
            avg_speed = self.vehicle.position / self.elapsed_time * 3.6
            self.log.append(f"📊 Distance traveled: {self.vehicle.position:.1f}m | Avg Speed: {avg_speed:.1f}km/h")


def main():
    app = QApplication(sys.argv)
    window = ADASGUI()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
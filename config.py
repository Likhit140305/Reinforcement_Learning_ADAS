# Simulation parameters
SIMULATION_CONFIG = {
    # Timing parameters
    'sensor_update_rate': 0.1,  # seconds between cycles
    'simulation_duration': 30,   # total runtime in seconds
    
    # Vehicle parameters
    'default_speed': 50,        # km/h
    'max_speed': 100,           # km/h
    'acceleration_rate': 10,     # km/h per second
    'deceleration_rate': 20,     # km/h per second
    
    # Safety thresholds
    'safe_distance': 10,        # meters
    'emergency_brake_distance': 5,  # meters
    'high_speed_threshold': 80,  # km/h
    
    # Road parameters
    'lane_width': 3.5,          # meters
    'max_curvature': 0.05,      # maximum road curvature
    'max_lane_offset': 1.0      # meters from center
    
    
}
# System Configuration
SYSTEM_CONFIG = {
    'scheduler': {
        'time_quantum': 0.1,
        'max_tasks': 10
    },
    'memory': {
        'shared_mem_size': 1024,
        'buffer_size': 256
    },
    'vehicle': {
        'default_speed': 50,
        'max_speed': 100,
        'safe_distance': 10
    }
}

# CARLA Simulator Configuration
# Used exclusively by carla_env.py and carla_visual_main.py
# Does not affect Main.py or Advanced_ADAS_simulator.py
CARLA_CONFIG = {
    # Connection
    'host': 'localhost',
    'port': 2000,
    'timeout': 10.0,                     # seconds to wait for CARLA server

    # Camera sensor
    'image_width': 84,                   # pixels
    'image_height': 84,                  # pixels
    'camera_fov': 110,                   # degrees, wide FOV for front camera
    'camera_pos': {                      # relative to vehicle centre
        'x': 2.0,                        # forward (meters)
        'y': 0.0,                        # lateral (meters)
        'z': 1.4                         # height  (meters)
    },

    # Simulation timing
    'sync_mode': True,                   # synchronous tick (deterministic)
    'fixed_delta_seconds': 0.05,         # 20 Hz world step

    # Ego vehicle
    'ego_vehicle_bp': 'vehicle.tesla.model3',

    # Visual RL runtime parameters
    'visual_rl_confidence_threshold': 0.6,   # below this → pure planner fallback
    'action_cooldown_ticks': 5,              # ticks to lock after lane-change
    'inference_budget_ms': 10.0,             # target max per-cycle inference time

    # Control smoothing
    'steering_smooth_alpha': 0.6,        # exponential moving average weight
    'throttle_smooth_alpha': 0.5,
}
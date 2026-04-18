# sensor_module.py

import random

def simulate_sensor_input(sensor_type):
    """
    Simulate reading data from a sensor.
    Returns a float value depending on sensor type.
    """
    if sensor_type == "camera":
        return random.uniform(0, 1)  # Simulates object detection confidence
    elif sensor_type == "lidar":
        return random.uniform(1, 100)  # Simulates distance in meters
    elif sensor_type == "radar":
        return random.uniform(1, 150)  # Simulates speed in km/h
    else:
        raise ValueError("Unknown sensor type")

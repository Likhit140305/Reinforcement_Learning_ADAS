def process_perception(camera_data, lidar_data, radar_data):
    """
    Processes data from camera, lidar, and radar to generate a unified perception output.

    Returns:
        A dictionary with perceived objects and threat levels.
    """
    perception_output = {
        "time": camera_data.get("time"),
        "objects": [],
        "threat_detected": False,
        "details": {}
    }

    # Object detection from camera
    detected_objects = camera_data.get("objects", [])
    perception_output["objects"].extend(detected_objects)

    # Use lidar distance to determine if an object is dangerously close
    if lidar_data.get("distance", 1000) < 10:
        perception_output["threat_detected"] = True
        perception_output["details"]["close_object"] = True

    # Use radar speed to determine if fast approaching object is present
    if radar_data.get("speed", 0) > 80:
        perception_output["threat_detected"] = True
        perception_output["details"]["high_speed_object"] = True

    return perception_output

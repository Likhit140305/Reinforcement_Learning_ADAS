def execute_control_action(plan):
    """
    Converts the plan into vehicle control commands.

    Args:
        plan (str): Action plan from the planner.

    Returns:
        dict: Control signals including speed, brake, and alert status.
    """
    if plan == "emergency_stop":
        return {
            "speed": 0,
            "brake": True,
            "alert_driver": True
        }
    elif plan == "slow_down":
        return {
            "speed": 20,  # Reduced speed
            "brake": True,
            "alert_driver": False
        }
    else:  # "continue"
        return {
            "speed": 50,  # Normal cruising speed
            "brake": False,
            "alert_driver": False
        }

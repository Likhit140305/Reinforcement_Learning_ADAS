import random

class LightweightRLAgent:
    """
    A lightweight, low-latency reinforcement learning agent designed for
    real-time ADAS decision making. Uses a dict-based Q-table for fast inference.
    """
    def __init__(self, learning_rate=0.1, discount_factor=0.9, epsilon=0.1, cooldown_ticks=10):
        self.actions = [
            "maintain_speed", "reduce_speed", "emergency_brake", 
            "change_lane_left", "change_lane_right"
        ]
        self.q_table = {}
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        
        # Internal memory for cooldowns
        self.cooldown_ticks = cooldown_ticks
        self.cooldown_counter = 0
        self.last_action = "maintain_speed"
        
    def _discretize_state(self, state):
        """
        Convert continuous state:
        [vehicle_speed, front_object_distance, collision_risk_flag, lane_departure_flag, lane_offset]
        into a discrete tuple suitable for Q-table indexing.
        """
        try:
            speed, dist, collision_risk, lane_departure, offset = state
            
            # Discretize continuous values
            speed_bin = int(speed // 10)  # e.g., 55 km/h -> 5
            dist_bin = int(dist // 10) if dist != float('inf') else 99
            offset_bin = round(offset, 1) # simple rounding to 1 decimal place
            
            return (speed_bin, dist_bin, bool(collision_risk), bool(lane_departure), offset_bin)
        except Exception:
            # Fallback safe state
            return (0, 0, True, False, 0.0)

    def _rule_based_policy(self, state):
        """
        Rule-augmented deterministic policy for uninitialized states.
        Speeds up learning and provides sensible defaults.
        """
        speed, dist, collision_risk, lane_departure, offset = state
        
        if collision_risk or dist < 15:
            return "reduce_speed", 0.95
        elif lane_departure:
            if offset > 0:
                return "change_lane_right", 0.8
            else:
                return "change_lane_left", 0.8
        elif dist < 40 and speed > 30:
            return "change_lane_left", 0.7 # simple overtake tendency
        else:
            return "maintain_speed", 0.6

    def get_action(self, state):
        """
        Get an action and probability/confidence for taking it.
        Returns: (action: str, confidence: float)
        """
        # Apply cooldown lock to prevent oscillations
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            return self.last_action, 0.9
            
        discrete_state = self._discretize_state(state)
        
        # Initialize state action values if not present
        if discrete_state not in self.q_table:
            self.q_table[discrete_state] = {a: 0.0 for a in self.actions}
            rule_action, rule_confidence = self._rule_based_policy(state)
            self.q_table[discrete_state][rule_action] = 1.0 
            
            action = rule_action
            confidence = rule_confidence
        else:
            # Exploration
            if random.random() < self.epsilon:
                action = random.choice(self.actions)
                confidence = 0.4  # Low confidence for random exploratory steps
            else:
                # Exploitation
                q_values = self.q_table[discrete_state]
                # Calculate margin between highest and second highest
                sorted_actions = sorted(q_values.items(), key=lambda item: item[1], reverse=True)
                best_action, best_q = sorted_actions[0]
                second_best_q = sorted_actions[1][1]
                
                margin = best_q - second_best_q
                
                action = best_action
                # Clamp confidence between 0.5 (low margin) and 0.95 (high margin)
                confidence = min(0.95, max(0.5, 0.5 + margin * 0.5))
                
        # Handle rule triggers explicitly to raise confidence for emergency
        speed, dist, collision_risk, lane_departure, offset = state
        if action == "reduce_speed" and (collision_risk or dist < 15):
            confidence = 0.95
        if action == "emergency_brake":
            confidence = 0.99

        # Trigger cooldown for drastic maneuvers
        if action in ["change_lane_left", "change_lane_right"]:
            self.cooldown_counter = self.cooldown_ticks
            
        self.last_action = action
        return action, confidence

    def update(self, state, action, reward, next_state):
        """
        Standard Q-learning update step. Fast O(1) operations.
        """
        curr_state_d = self._discretize_state(state)
        next_state_d = self._discretize_state(next_state)
        
        # Ensure states exist in Q-table
        if curr_state_d not in self.q_table:
            self.q_table[curr_state_d] = {a: 0.0 for a in self.actions}
            rule_action, _ = self._rule_based_policy(state)
            self.q_table[curr_state_d][rule_action] = 1.0
            
        if next_state_d not in self.q_table:
            self.q_table[next_state_d] = {a: 0.0 for a in self.actions}
            rule_action, _ = self._rule_based_policy(next_state)
            self.q_table[next_state_d][rule_action] = 1.0
            
        # Q-learning formula
        best_next_q = max(self.q_table[next_state_d].values())
        current_q = self.q_table[curr_state_d][action]
        
        # Update
        new_q = current_q + self.lr * (reward + self.gamma * best_next_q - current_q)
        self.q_table[curr_state_d][action] = new_q
        
    def calculate_reward(self, current_action, safety_overrides, final_action, collision=False):
        """
        Simple reward formulation based on safety and overrides.
        """
        if collision:
            return -100.0
        if safety_overrides and final_action != current_action:
            return -10.0
        elif current_action in ["emergency_brake", "reduce_speed"] and not safety_overrides:
            return 2.0
        elif current_action == final_action:
            return 1.0 # Base reward
        return 0.0

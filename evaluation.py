"""
evaluation.py - Evaluation Pipeline for RL vs Baselines
=======================================================
Runs evaluation episodes to compare VisualRLAgent against Random and Rule-based baselines.
Generates performance metrics and Matplotlib plots.
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt

# Academic style settings
plt.rcParams.update({
    "figure.figsize": (8, 5),
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.5,
    "grid.linestyle": "--",
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "lines.linewidth": 1.5,
    "legend.fontsize": 11,
})

ACTIONS = [
    "maintain_speed",
    "reduce_speed",
    "emergency_brake",
    "change_lane_left",
    "change_lane_right",
]

def evaluate_agent(env_runner_func, agent_type, episodes=50, max_steps=1000):
    """
    Evaluates an agent over a given number of episodes.
    env_runner_func: A lambda or function that runs 1 episode and returns a metrics dict:
                     {"reward": R, "collisions": C, "ttc_violations": T, "distance": D, "episode_length": L}
    agent_type: string representing the policy ("RL", "Random", "Rule-based")
    """
    print(f"Evaluating {agent_type} policy for {episodes} episodes...")
    
    metrics = {
        "reward": [],
        "collisions": [],
        "ttc_violations": [],
        "distance": [],
        "episode_length": []
    }
    
    for ep in range(episodes):
        ep_metrics = env_runner_func(agent_type, max_steps)
        for k in metrics:
            metrics[k].append(ep_metrics.get(k, 0))
            
        if (ep + 1) % 10 == 0:
            print(f"  Episode {ep+1}/{episodes} completed.")
            
    # Calculate Averages
    results = {k: np.mean(v) for k, v in metrics.items()}
    return results, metrics

def generate_evaluation_plots(metrics_history, agent_type="RL", output_dir="rl_evaluation_plots"):
    """
    Generates academic plots for the evaluation metrics over episodes.
    metrics_history is the raw lists dict returned by evaluate_agent().
    """
    os.makedirs(output_dir, exist_ok=True)
    episodes = np.arange(1, len(metrics_history["reward"]) + 1)
    window_size = max(1, len(episodes) // 10)
    
    def smooth(data):
        if len(data) < window_size:
            return data
        return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

    raw_rewards = np.array(metrics_history["reward"])
    smoothed_rewards = smooth(raw_rewards)
    smoothed_episodes = episodes[len(episodes) - len(smoothed_rewards):]

    collision_rate = np.array(metrics_history["collisions"])
    smoothed_collisions = smooth(collision_rate)

    ttc_violations = np.array(metrics_history["ttc_violations"])
    smoothed_ttc = smooth(ttc_violations)

    avg_speed = np.array(metrics_history["distance"]) / (np.array(metrics_history["episode_length"]) + 1e-5)
    smoothed_efficiency = smooth(avg_speed)

    rolling_var = []
    for i in range(len(raw_rewards)):
        start = max(0, i - window_size)
        rolling_var.append(np.var(raw_rewards[start:i+1]))
    rolling_var = np.array(rolling_var)

    color_raw = "lightgray"
    color_smooth = "#1f77b4"

    # 1. Learning Curve
    plt.figure()
    plt.plot(episodes, raw_rewards, color=color_raw, alpha=0.7, label=f"Raw Reward")
    plt.plot(smoothed_episodes, smoothed_rewards, color=color_smooth, linewidth=2, label=f"Moving Avg (W={window_size})")
    plt.title(f"Learning Curve ({agent_type})")
    plt.xlabel("Episodes")
    plt.ylabel("Total Reward")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{agent_type}_1_learning_curve.png"), dpi=300)
    plt.close()

    # 2. Collision Rate
    plt.figure()
    plt.plot(episodes, collision_rate, color=color_raw, alpha=0.7, label="Raw Collisions")
    plt.plot(smoothed_episodes, smoothed_collisions, color="#d62728", linewidth=2, label="Moving Avg")
    plt.title(f"Collision Count vs Episodes ({agent_type})")
    plt.xlabel("Episodes")
    plt.ylabel("Collisions per Episode")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{agent_type}_2_collision_rate.png"), dpi=300)
    plt.close()

    # 3. TTC Violations
    plt.figure()
    plt.plot(episodes, ttc_violations, color=color_raw, alpha=0.7, label="Raw Violations")
    plt.plot(smoothed_episodes, smoothed_ttc, color="#ff7f0e", linewidth=2, label="Moving Avg")
    plt.title(f"Safety Violations (TTC < 2s) ({agent_type})")
    plt.xlabel("Episodes")
    plt.ylabel("Number of Violations")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{agent_type}_3_ttc_violations.png"), dpi=300)
    plt.close()

    # 4. Efficiency
    plt.figure()
    plt.plot(episodes, avg_speed, color=color_raw, alpha=0.7, label="Raw Avg Speed")
    plt.plot(smoothed_episodes, smoothed_efficiency, color="#2ca02c", linewidth=2, label="Moving Avg")
    plt.title(f"Driving Efficiency vs Episodes ({agent_type})")
    plt.xlabel("Episodes")
    plt.ylabel("Average Speed (v)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{agent_type}_4_efficiency.png"), dpi=300)
    plt.close()

    # 5. Stability
    plt.figure()
    plt.plot(episodes, rolling_var, color="#9467bd", linewidth=2, label="Rolling Variance")
    plt.title(f"Policy Stability ({agent_type})")
    plt.xlabel("Episodes")
    plt.ylabel("Reward Variance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{agent_type}_5_stability.png"), dpi=300)
    plt.close()

def generate_comparison_table(results_dict):
    """
    results_dict: {"RL": results_rl, "Random": results_random, "Rule-based": results_rb}
    """
    markdown_output = "| Model | Reward | Collisions | TTC Violations | Distance |\n"
    markdown_output += "|---|---|---|---|---|\n"
    
    for agent_type, res in results_dict.items():
        markdown_output += f"| {agent_type} | {res['reward']:.2f} | {res['collisions']:.2f} | {res['ttc_violations']:.2f} | {res['distance']:.2f} |\n"
        
    print("\nFinal Comparison Pipeline Results:")
    print(markdown_output)
    return markdown_output

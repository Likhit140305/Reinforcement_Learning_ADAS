# Structural Architecture Guide

This project features a real-time multithreaded simulation framework for testing Advanced Driver Assistance Systems (ADAS). It implements a concurrent message-broker (RTOS-inspired) system running synchronous sub-tasks.

Below are the two fundamental architectures present in the simulation system. 

## 1. Native Rule-Based ADAS Architecture

This diagram illustrates the original, strictly rule-based behavior of the fallback path-planner. Here, the deterministic PathPlanner makes all trajectory generation and collision avoidance decisions alone based directly on the outputs of the perception layer.

```mermaid
graph TD
  %% Sensors Block
  subgraph Sensors["Sensor Subsystem"]
    Cam[Camera Simulator]
    Lid[LiDAR Simulator]
    Rad[Radar Simulator]
  end

  %% Perception Block
  subgraph Perception["Perception Subsystem (AsyncPerceptionProcessor)"]
    Proc[Data Fusion & Threat Evaluation]
  end

  %% Core Rule-Based ADAS
  subgraph CoreADAS["Core Path Planning"]
    Plan[PathPlanner]
    P_Rules{Rule Matrix}
    P_Traj[Trajectory Generator]
  end

  %% Vehicle State & Actuation
  subgraph ControlSystem["Control Architecture"]
    PID[VehicleController / PID]
  end
  
  VS[Global Vehicle State]

  %% Data Flow Native
  Cam -->|Raw Images/Lane Lines| Proc
  Lid -->|Point Clouds/Distances| Proc
  Rad -->|Object Velocities/Distance| Proc
  
  Proc -->|Structured Perception Objects| P_Rules
  VS   -->|Current Speed/Pos| P_Rules
  
  P_Rules -->|Target Actions| P_Traj
  P_Traj  -->|Predicted Collisions| P_Rules
  P_Traj  -->|Verified Trajectory Plan| PID
  
  PID -->|Throttle / Brake / Steering| VS
```

<br><br>

## 2. Hybrid RL-Integrated ADAS Architecture

This diagram demonstrates the modern integrated system. We introduce a continuous learning `LightweightRLAgent` making the high-level cognitive maneuver choices (such as *"take this overtake window"* or *"maintain speed limit"*). The original native `PathPlanner` is demoted into a mandatory, final "Safety Shield" matrix that validates the RL agent's output. If the agent makes a dangerous move, the shield overrides it, penalizes the agent, and prevents catastrophic crashes. 

```mermaid
graph TD
  %% Sensors Block
  subgraph Sensors["Sensor Subsystem"]
    Cam[Camera Simulator]
    Lid[LiDAR Simulator]
    Rad[Radar Simulator]
  end

  %% Perception Block
  subgraph Perception["Perception Subsystem"]
    Proc[Data Fusion & Threat Evaluation]
  end

  %% RL Layer
  subgraph RL["Intelligent Decision Layer"]
    QTable[LightweightRLAgent Q-Table]
    Gating{Confidence Gating}
  end

  %% Core Rule-Based ADAS (Now functioning as Safety Shield)
  subgraph CoreADAS["Path Planning Safety Shield"]
    Plan[PathPlanner]
    P_Rules{Override Matrix}
    P_Traj[Trajectory Collision Predictor]
  end

  %% Vehicle State & Actuation
  subgraph ControlSystem["Control Architecture"]
    PID[VehicleController / PID]
  end
  
  VS[Global Vehicle State]
  
  %% Data Flow Integrated
  Cam --> Proc
  Lid --> Proc
  Rad --> Proc
  
  Proc -->|Discretized State| QTable
  VS   -->|Speed/Pos| QTable
  
  QTable -->|RL Action Request| Gating
  
  %% Low confidence routes
  Gating -.->|Low Confidence| Plan
  
  %% High confidence routes
  Gating -->|High Confidence Proposal| P_Rules
  
  Proc -->|Distance Threats| P_Rules
  VS -->|Speed/Pos| P_Rules
  
  P_Rules -->|Overrides / Validations| P_Traj
  P_Traj  -->|Pre-emptive Collision Feedback| P_Rules
  
  %% Loop back rewards
  P_Rules -.->|Overridden Action Penalties| QTable
  
  P_Traj  -->|Final Safely Executed Plan| PID
  PID --> VS
```

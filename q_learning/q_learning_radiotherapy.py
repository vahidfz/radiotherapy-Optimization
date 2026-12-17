
import numpy as np
import pandas as pd

# =====================================================
# 1. GET INPUTS
# =====================================================

def get_float(message, default):
    value = input(f"{message} [default={default}]: ").strip()
    return float(value) if value else default


def get_int(message, default):
    value = input(f"{message} [default={default}]: ").strip()
    return int(value) if value else default


print("\n===== RADIOTHERAPY Q-LEARNING SIMULATOR =====\n")

total_sessions = get_int("Total treatment sessions", 25)

planned_ntcp = get_float(
    "Planned NTCP (%)", 10
)

current_ntcp = get_float(
    "Current estimated NTCP (%)", 13
)

max_replans = get_int(
    "Maximum allowed replanning actions", 2
)

continue_drift = get_float(
    "Mean change in Delta NTCP per session if Continue (%)",
    0.10
)

replan_effect = get_float(
    "Mean reduction in Delta NTCP after Re-plan (%)",
    1.0
)

noise_sd = get_float(
    "Standard deviation of NTCP change (%)",
    0.5
)

replan_cost = get_float(
    "Resource penalty per Re-plan",
    0.2
)

threshold = get_float(
    "Threshold for the threshold-based policy (%)",
    2.0
)

episodes = get_int(
    "Number of Q-learning training episodes",
    30000
)

evaluation_runs = get_int(
    "Number of simulation runs for evaluation",
    5000
)

learning_rate = 0.10
discount_factor = 0.95
epsilon = 0.20

# Reproducibility
np.random.seed(42)

# Initial state
initial_delta = current_ntcp - planned_ntcp

if total_sessions <= 0:
    raise ValueError("Total sessions must be positive.")

if not (0 <= planned_ntcp <= 100 and 0 <= current_ntcp <= 100):
    raise ValueError("NTCP values must be between 0 and 100.")

if max_replans < 0:
    raise ValueError("Maximum replans cannot be negative.")

if noise_sd < 0 or replan_effect < 0:
    raise ValueError("Noise and replanning effect cannot be negative.")

if episodes <= 0 or evaluation_runs <= 0:
    raise ValueError("Training and evaluation runs must be positive.")

# =====================================================
# 2. DEFINE STATE SPACE
# =====================================================

# Delta NTCP is represented in percentage points.
# The discretization step is 1 percentage point.

delta_min = -20.0
delta_max = 30.0
delta_step = 1.0

delta_bins = np.arange(
    delta_min,
    delta_max + delta_step,
    delta_step
)

n_delta = len(delta_bins)

# Actions:
# 0 = Continue
# 1 = Re-plan

ACTIONS = {
    0: "Continue",
    1: "Re-plan"
}

# Q-table dimensions:
# session, delta NTCP, remaining replans, action

Q = np.zeros((
    total_sessions + 1,
    n_delta,
    max_replans + 1,
    2
))


def delta_to_index(delta):
    delta = np.clip(delta, delta_min, delta_max)

    return int(
        np.argmin(np.abs(delta_bins - delta))
    )


def get_valid_actions(budget):
    if budget > 0:
        return [0, 1]

    return [0]


def choose_action(stage, delta, budget, exploration=False):
    idx = delta_to_index(delta)

    valid_actions = get_valid_actions(budget)

    if exploration and np.random.random() < epsilon:
        return np.random.choice(valid_actions)

    q_values = Q[stage, idx, budget, valid_actions]

    return valid_actions[int(np.argmax(q_values))]


# =====================================================
# 3. DEFINE ENVIRONMENT TRANSITION
# =====================================================

def transition(delta, budget, action):

    new_budget = budget

    random_noise = np.random.normal(0, noise_sd)

    if action == 0:

        # Continue treatment
        change = continue_drift + random_noise

    else:

        # Re-planning treatment
        change = (
            continue_drift
            - replan_effect
            + random_noise
        )

        new_budget -= 1

    new_delta = delta + change

    new_delta = np.clip(
        new_delta,
        delta_min,
        delta_max
    )

    return new_delta, new_budget


# =====================================================
# 4. Q-LEARNING TRAINING
# =====================================================

print("\nTraining Q-Learning model...\n")

for episode in range(episodes):

    delta = initial_delta
    budget = max_replans

    for stage in range(total_sessions):

        action = choose_action(
            stage,
            delta,
            budget,
            exploration=True
        )

        next_delta, next_budget = transition(
            delta,
            budget,
            action
        )

        # Replanning resource penalty
        reward = -replan_cost if action == 1 else 0.0

        # Terminal reward:
        # Lower final Delta NTCP is better.

        if stage == total_sessions - 1:

            reward += -next_delta

            target = reward

        else:

            next_idx = delta_to_index(next_delta)

            next_valid_actions = get_valid_actions(
                next_budget
            )

            future_value = np.max(
                Q[
                    stage + 1,
                    next_idx,
                    next_budget,
                    next_valid_actions
                ]
            )

            target = (
                reward
                + discount_factor * future_value
            )

        current_idx = delta_to_index(delta)

        old_value = Q[
            stage,
            current_idx,
            budget,
            action
        ]

        Q[
            stage,
            current_idx,
            budget,
            action
        ] = (
            old_value
            + learning_rate * (target - old_value)
        )

        delta = next_delta
        budget = next_budget


print("Training completed.")


# =====================================================
# 5. DEFINE DIFFERENT POLICIES
# =====================================================

def policy_action(policy, stage, delta, budget):

    if policy == "Q-Learning":

        return choose_action(
            stage,
            delta,
            budget
        )

    elif policy == "Always Continue":

        return 0

    elif policy == "Threshold Policy":

        if budget > 0 and delta >= threshold:
            return 1

        return 0

    else:
        raise ValueError("Unknown policy")


# =====================================================
# 6. EVALUATE POLICIES
# =====================================================

def evaluate_policy(policy):

    trajectories = []

    for run in range(evaluation_runs):

        delta = initial_delta
        budget = max_replans

        trajectory = []

        for stage in range(total_sessions):

            action = policy_action(
                policy,
                stage,
                delta,
                budget
            )

            next_delta, next_budget = transition(
                delta,
                budget,
                action
            )

            actual_ntcp = np.clip(
                planned_ntcp + next_delta,
                0,
                100
            )

            health_complement = 100 - actual_ntcp

            trajectory.append({
                "Session": stage + 1,
                "Delta_NTCP": delta,
                "Actual_NTCP": np.clip(
                    planned_ntcp + delta, 0, 100
                ),
                "Action": ACTIONS[action],
                "Replans_Remaining": budget,
                "Expected_Future_Sessions": (
                    total_sessions - stage - 1
                )
            })

            delta = next_delta
            budget = next_budget

        trajectories.append({
            "History": trajectory,
            "Final_Delta": delta,
            "Final_NTCP": np.clip(
                planned_ntcp + delta, 0, 100
            ),
            "Final_Health_Complement": (
                100 - np.clip(
                    planned_ntcp + delta, 0, 100
                )
            ),
            "Replans_Used": (
                max_replans - budget
            ),
            "Replans_Remaining": budget
        })

    return trajectories


# =====================================================
# 7. RUN ALL POLICIES
# =====================================================

policies = [
    "Q-Learning",
    "Always Continue",
    "Threshold Policy"
]

results = {}

for policy in policies:

    print(f"\nEvaluating: {policy}")

    results[policy] = evaluate_policy(policy)


# =====================================================
# 8. POLICY COMPARISON REPORT
# =====================================================

comparison_rows = []

for policy, runs in results.items():

    final_deltas = [
        x["Final_Delta"] for x in runs
    ]

    final_ntcps = [
        x["Final_NTCP"] for x in runs
    ]

    final_health = [
        x["Final_Health_Complement"] for x in runs
    ]

    replans_used = [
        x["Replans_Used"] for x in runs
    ]

    comparison_rows.append({

        "Policy": policy,

        "Mean_Final_Delta_NTCP_%": np.mean(
            final_deltas
        ),

        "Mean_Final_NTCP_%": np.mean(
            final_ntcps
        ),

        "Mean_Health_Complement_%": np.mean(
            final_health
        ),

        "Mean_Replans_Used": np.mean(
            replans_used
        ),

        "Probability_Delta_Increased_%": (
            np.mean(
                np.array(final_deltas) > initial_delta
            ) * 100
        )

    })


comparison_df = pd.DataFrame(comparison_rows)

print("\n===== POLICY COMPARISON =====\n")

print(
    comparison_df.round(3).to_string(index=False)
)


# =====================================================
# 9. DETAILED Q-LEARNING STAGE REPORT
# =====================================================

q_runs = results["Q-Learning"]

stage_rows = []

for stage in range(total_sessions):

    deltas = []
    actual_ntcps = []
    actions = []
    budgets = []
    future_sessions = []

    for run in q_runs:

        record = run["History"][stage]

        deltas.append(record["Delta_NTCP"])
        actual_ntcps.append(record["Actual_NTCP"])
        actions.append(record["Action"])
        budgets.append(record["Replans_Remaining"])
        future_sessions.append(
            record["Expected_Future_Sessions"]
        )

    replan_probability = (
        np.mean(
            np.array(actions) == "Re-plan"
        ) * 100
    )

    continue_probability = 100 - replan_probability

    recommended_action = (
        "Re-plan"
        if replan_probability > 50
        else "Continue"
    )

    stage_rows.append({

        "Session": stage + 1,

        "Mean_Delta_NTCP_%": np.mean(deltas),

        "Mean_Actual_NTCP_%": np.mean(actual_ntcps),

        "Mean_Health_Complement_%": (
            100 - np.mean(actual_ntcps)
        ),

        "Replan_Probability_%": replan_probability,

        "Continue_Probability_%": continue_probability,

        "Suggested_Action": recommended_action,

        "Mean_Replans_Remaining": np.mean(budgets),

        "Expected_Future_Sessions": np.mean(
            future_sessions
        )

    })


stage_df = pd.DataFrame(stage_rows)

print("\n===== Q-LEARNING STAGE REPORT =====\n")

print(
    stage_df.round(3).to_string(index=False)
)


# =====================================================
# 10. FINAL PATIENT STATUS
# =====================================================

final_rows = []

for run in q_runs:

    final_rows.append({

        "Final_Delta_NTCP_%": run["Final_Delta"],

        "Final_Actual_NTCP_%": run["Final_NTCP"],

        "Final_Health_Complement_%": (
            run["Final_Health_Complement"]
        ),

        "Replans_Used": run["Replans_Used"],

        "Replans_Remaining": run["Replans_Remaining"]

    })


final_df = pd.DataFrame(final_rows)

print("\n===== EXPECTED FINAL PATIENT STATUS =====\n")

print(
    final_df.mean().round(3).to_string()
)


# =====================================================
# 11. EXPORT REPORTS
# =====================================================

comparison_df.to_csv(
    "policy_comparison.csv",
    index=False
)

stage_df.to_csv(
    "q_learning_stage_report.csv",
    index=False
)

final_df.to_csv(
    "q_learning_final_status.csv",
    index=False
)

print("\nReports saved successfully:")
print("1. policy_comparison.csv")
print("2. q_learning_stage_report.csv")
print("3. q_learning_final_status.csv")

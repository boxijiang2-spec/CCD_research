import numpy as np
import matplotlib.pyplot as plt
from Compu_TSR_Load_Speed import calculate_steady_state_lambda
from From_Surro_To_Param import Design_to_param
from failure_rate_calc import calc_failure
from cost_model import calc_cost

# Global simulation settings
T = 19
time = np.arange(T + 1)
f0 = 0.01
fr_range = np.linspace(0, 2 * f0, 41)

sigma_noise = 0.001
flow = 1.4  # m/s
num_turbines = 1000
r, rho = 1.4, 1025

# Utility functions
def get_nearest_state_index(fr_value, fr_range):
    return np.abs(fr_range - fr_value).argmin()

def get_control_action(t, fr_value, policy_matrix, fr_range):
    s_idx = get_nearest_state_index(fr_value, fr_range)
    return policy_matrix[t, s_idx]

def simulate_design(best_design, policy_matrix):
    predicted_cp, coeffdesign = Design_to_param(best_design)
    costs, incomes = [], []

    for _ in range(num_turbines):
        f = np.zeros(T + 1)
        f[0] = f0
        income = 0
        total_cost = 0

        for t in range(1, T + 1):
            k_q = get_control_action(t, f[t - 1], policy_matrix, fr_range)
            lam, x_t, u_t = calculate_steady_state_lambda(k_q, coeffdesign, flow, r=r, rho=rho)
            noise = np.random.normal(0, sigma_noise)
            f[t] = calc_failure(f[t - 1], t, T, u_t, x_t, best_design) + noise
            power = x_t * u_t
            _, revenue, cost =calc_cost(f[t], power)
            income += revenue
            total_cost += cost

        costs.append(total_cost)
        incomes.append(income)

    return np.array(costs), np.array(incomes)


# === Example Usage ===
# Load saved results
data = np.load('results_rccd.npz')
best_design = data['best_design']
policy = data['best_policy']

data2 = np.load('results_sequential.npz')
best_design2 = data2['best_design']
policy2 = data2['best_policy']

designs = [best_design, best_design2]
policies = [policy, policy2]

# Simulate all designs
all_costs, all_incomes = [], []
colors = plt.cm.viridis(np.linspace(0, 1, len(designs)))

# Plot setup
plt.figure(figsize=(10, 6))

for i, (design, policy_matrix) in enumerate(zip(designs, policies)):
    costs, incomes = simulate_design(design, policy_matrix)
    rewards = incomes - costs
    all_costs.extend(costs)
    all_incomes.extend(incomes)
    if i ==0:
        plt.scatter(costs, incomes, label="RCCD", color='lightblue')
    if i ==1:
        plt.scatter(costs, incomes, label="Sequential", color='lightgreen')

    # Statistics
    mean_cost = np.mean(costs)
    mean_income = np.mean(incomes)
    rms_cost = np.sqrt(np.mean(np.square(costs)))
    rms_income = np.sqrt(np.mean(np.square(incomes)))

    plt.plot(mean_cost, mean_income, 'o', color='black', markersize=10)
    # plt.text(mean_cost, mean_income, f"Mean {i + 1}", fontsize=12, ha='center', va='bottom')

    # Statistics
    mean_reward = np.mean(rewards)
    rms_reward = np.sqrt(np.mean(rewards**2))

    # Place stats at a fixed offset for readability
    x_text = np.percentile(costs, 90)
    y_text = np.percentile(incomes, 50) - i * 0.05 * np.ptp(incomes)
    stats_text = f" R = $ {mean_reward:.1f}"
    #plt.text(2500, y_text, stats_text, fontsize=16, color='black')
    plt.text(x_text, y_text, stats_text, fontsize=12, color='black')


# Reward contour
all_costs = np.array(all_costs)
all_incomes = np.array(all_incomes)
R = all_incomes - all_costs

# xgrid = np.linspace(all_costs.min(), all_costs.max(), grid_res)
# ygrid = np.linspace(all_incomes.min(), all_incomes.max(), grid_res)
xgrid = np.linspace(all_costs.min(), all_costs.max())
ygrid = np.linspace(all_incomes.min(), all_incomes.max())
X, Y = np.meshgrid(xgrid, ygrid)
Z = Y - X  # Reward

contour = plt.contour(X, Y, Z, levels=20, cmap='coolwarm', alpha=0.9)
plt.clabel(contour, inline=True, fontsize=10)

plt.xlabel("Replacement Cost ($)")
plt.ylabel("Power Income ($)")
plt.title("Power Income vs Replacement Cost with Reward Contour")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
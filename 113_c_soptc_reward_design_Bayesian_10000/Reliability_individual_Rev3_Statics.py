import numpy as np
import matplotlib.pyplot as plt
from Compu_TSR_Load_Speed import calculate_steady_state_lambda
from From_Surro_To_Param import Design_to_param
from failure_rate_calc import calc_failure
from cost_model import calc_cost
from matplotlib.lines import Line2D

# Global simulation settings
T = 19
time = np.arange(T + 1)
f0 = 0.02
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
data = np.load('results_rccd_calc_150_10000.npz')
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
plt.figure(figsize=(4, 2.8))  # IEEE single-column

all_costs = []
all_incomes = []

for i, (design, policy_matrix) in enumerate(zip(designs, policies)):
    costs, incomes = simulate_design(design, policy_matrix)
    rewards = incomes - costs
    all_costs.extend(costs)
    all_incomes.extend(incomes)

    color = 'tab:blue' if i == 0 else 'tab:green'
    label = "RCCD" if i == 0 else "Sequential"

    plt.scatter(costs, incomes, label=label, s=10, alpha=0.6, color=color)

    # Statistics
    mean_cost = np.mean(costs)
    mean_income = np.mean(incomes)
    print(mean_cost)
    print(mean_income)
    plt.plot(mean_cost, mean_income, 'o', color='black', markersize=5)

    mean_reward = np.mean(rewards)
    x_text = np.percentile(costs, 55)
    y_text = np.percentile(incomes, 55) - i * 0.05 * np.ptp(incomes)
    stats_text = rf"$\bar{{R}} = {mean_reward:.1f}$"
    plt.text(x_text, y_text, stats_text, fontsize=9, color='black')

# Reward contour
all_costs = np.array(all_costs)
all_incomes = np.array(all_incomes)
R = all_incomes - all_costs

xgrid = np.linspace(all_costs.min(), all_costs.max(), 100)
ygrid = np.linspace(all_incomes.min(), all_incomes.max(), 100)
X, Y = np.meshgrid(xgrid, ygrid)
Z = Y - X

contour = plt.contour(X, Y, Z, levels=15, cmap='coolwarm', linewidths=0.6)
plt.clabel(contour, inline=True, fontsize=7)

plt.xlabel("Replacement Cost (k$)", fontsize=9)
plt.ylabel("Power Income (k$)", fontsize=9)
plt.xticks(fontsize=8)
plt.yticks(fontsize=8)
plt.grid(True, linestyle='--', linewidth=0.4, alpha=0.6)

legend_elements = [
    Line2D([0], [0], marker='o', color='none', label='RCCD',
           markerfacecolor='tab:blue', markeredgecolor='none', markersize=5),
    Line2D([0], [0], marker='o', color='none', label='Sequential',
           markerfacecolor='tab:green',  markeredgecolor='none',markersize=5)
]
plt.legend(handles=legend_elements, fontsize=8, frameon=True, loc='lower right')

plt.tight_layout()
plt.savefig("cost_income_contour.png", dpi=600, bbox_inches='tight')
plt.show()
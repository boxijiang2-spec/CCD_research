import numpy as np
import matplotlib.pyplot as plt
from Compu_TSR_Load_Speed import calculate_steady_state_lambda
from From_Surro_To_Param import Design_to_param
from failure_rate_calc import calc_failure
from cost_model import calc_cost
import matplotlib.patches as mpatches

# Parameters
T = 19
time = np.arange(T + 1)
f0 = 0.02
fr_range = np.linspace(0, 2 * f0, 81)
replacement_cost = 10000
price_per_kWh = 0.15
sigma_noise = 0.001
flow = 1.4
r, rho = 1.4, 1025
num_farms = 30
turbines_per_farm = 400

# Helper functions
def get_nearest_state_index(fr_value, fr_range):
    return np.abs(fr_range - fr_value).argmin()

def get_control_action(t, fr_value, policy_matrix, fr_range):
    s_idx = get_nearest_state_index(fr_value, fr_range)
    return policy_matrix[t, s_idx]

def simulate(design, policy_matrix):
    _, coeffdesign = Design_to_param(design)
    failures = np.zeros((num_farms, T + 1))
    seasonal_power = np.zeros((num_farms, T + 1))
    seasonal_cost = np.zeros((num_farms, T + 1))

    for farm_id in range(num_farms):
        for _ in range(turbines_per_farm):
            f = np.zeros(T + 1)
            f[0] = f0
            for t in range(1, T + 1):
                k_q = get_control_action(t, f[t - 1], policy_matrix, fr_range)
                lam, x_t, u_t = calculate_steady_state_lambda(k_q, coeffdesign, flow, r=r, rho=rho)
                noise = np.random.normal(0, sigma_noise)
                f_prob = calc_failure(f[t - 1], t, T, u_t, x_t,design) + noise
                f_prob = np.clip(f_prob, 0, 1)

                failed = np.random.rand() < f_prob
                if failed:
                    failures[farm_id, t] += 1
                    seasonal_cost[farm_id, t] += replacement_cost
                else:
                    seasonal_power[farm_id, t] += x_t * u_t

                f[t] = f_prob

    _, powerrev, _ = calc_cost(f0, seasonal_power, coste=0.15, cost0=10000, h=1944)
    reward = powerrev - seasonal_cost
    return failures[:, 1:19], seasonal_power[:, 1:19], reward[:, 1:19]

# Combine every 2 seasons: shape (num_farms, 10)
def combine_every_two_seasons(data):
    # Ensure even number of columns
    assert data.shape[1] % 2 == 0, "T must be even for 2-season grouping"
    return data.reshape(data.shape[0], -1, 2).mean(axis=2)

# Load designs and policies
data1 = np.load('results_rccd_calc_150_10000.npz')
design1 = data1['best_design']
policy1 = data1['best_policy']

data2 = np.load('results_sequential.npz')  # a second policy for another design
design2 = data2['best_design']
policy2 = data2['best_policy']

# Simulate both
fail1, power1, reward1 = simulate(design1, policy1)
fail2, power2, reward2 = simulate(design2, policy2)

power1 = power1*1.9/1000
power2 = power2*1.9/1000

# Print average statistics per farm
avg_fail1 = np.mean(fail1)
avg_power1 = np.mean(power1)
avg_reward1 = np.mean(reward1)

avg_fail2 = np.mean(fail2)
avg_power2 = np.mean(power2)
avg_reward2 = np.mean(reward2)

print("=== Average per Farm across All Seasons ===")
print(f"RCCD - Failures: {avg_fail1:.2f}, Power: {avg_power1:.1f} kWh, Reward: ${avg_reward1:.1f}")
print(f"Sequential - Failures: {avg_fail2:.2f}, Power: {avg_power2:.1f} kWh, Reward: ${avg_reward2:.1f}")

# Reduce each dataset
fail1 = combine_every_two_seasons(fail1)
fail2 = combine_every_two_seasons(fail2)
power1 = combine_every_two_seasons(power1)
power2 = combine_every_two_seasons(power2)
reward1 = combine_every_two_seasons(reward1)
reward2 = combine_every_two_seasons(reward2)

# # Print average statistics per farm
# avg_fail1 = np.mean(fail1)
# avg_power1 = np.mean(power1)
# avg_reward1 = np.mean(reward1)
#
# avg_fail2 = np.mean(fail2)
# avg_power2 = np.mean(power2)
# avg_reward2 = np.mean(reward2)
#
# print("=== Average per Farm across All Seasons ===")
# print(f"RCCD - Failures: {avg_fail1:.2f}, Power: {avg_power1:.1f} kWh, Reward: ${avg_reward1:.1f}")
# print(f"Sequential - Failures: {avg_fail2:.2f}, Power: {avg_power2:.1f} kWh, Reward: ${avg_reward2:.1f}")

# IEEE-style 3×1 layout, single-column width (~3.5 in)
fig, axs = plt.subplots(3, 1, figsize=(4, 6.5), sharex=True)
season_range = np.arange(2, 2 * fail1.shape[1] + 1, 2)
offset = 0.15

# Plot 1: Failures
axs[0].boxplot(fail1, positions=season_range - offset, widths=0.3,
               patch_artist=True, showfliers=False,
               boxprops=dict(facecolor='tab:blue'), medianprops=dict(color='black'))
axs[0].boxplot(fail2, positions=season_range + offset, widths=0.3,
               patch_artist=True, showfliers=False,
               boxprops=dict(facecolor='tab:green'), medianprops=dict(color='black'))
axs[0].set_ylabel("Failures", fontsize=9)
axs[0].set_title("(a) Turbine Failures", fontsize=9)

# Plot 2: Power
axs[1].boxplot(power1, positions=season_range - offset, widths=0.3,
               patch_artist=True, showfliers=False,
               boxprops=dict(facecolor='tab:blue'), medianprops=dict(color='black'))
axs[1].boxplot(power2, positions=season_range + offset, widths=0.3,
               patch_artist=True, showfliers=False,
               boxprops=dict(facecolor='tab:green'), medianprops=dict(color='black'))
axs[1].set_ylabel("Power (MWh)", fontsize=9)
axs[1].set_title("(b) Power Generation", fontsize=9)

# Plot 3: Reward
axs[2].boxplot(reward1, positions=season_range - offset, widths=0.3,
               patch_artist=True, showfliers=False,
               boxprops=dict(facecolor='tab:blue'), medianprops=dict(color='black'))
axs[2].boxplot(reward2, positions=season_range + offset, widths=0.3,
               patch_artist=True, showfliers=False,
               boxprops=dict(facecolor='tab:green'), medianprops=dict(color='black'))
axs[2].set_ylabel("Reward ($)", fontsize=9)
axs[2].set_title("(c) Reward", fontsize=9)
axs[2].set_xlabel("Season", fontsize=9)

# Shared x-ticks
for ax in axs:
    ax.set_xticks(season_range)
    ax.set_xticklabels([str(s) for s in season_range], fontsize=8)
    ax.tick_params(axis='y', labelsize=8)

# Create proxy artists for the legend
legend_black = mpatches.Patch(facecolor='tab:blue', label='RCCD')
legend_gray = mpatches.Patch(facecolor='tab:green', label='Sequential')

# Add legend to the first subplot
axs[0].legend(handles=[legend_black, legend_gray], fontsize=8, loc="upper right", frameon=False)

plt.tight_layout(pad=1.0)
plt.savefig("farm statics.png", dpi=600, bbox_inches='tight')
plt.show()
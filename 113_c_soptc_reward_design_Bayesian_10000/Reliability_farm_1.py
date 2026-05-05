import numpy as np
import matplotlib.pyplot as plt
from Compu_TSR_Load_Speed import calculate_steady_state_lambda
from From_Surro_To_Param import Design_to_param
from failure_rate_calc import calc_failure
from cost_model import calc_cost

# Parameters
T = 19
time = np.arange(T + 1)
f0 = 0.02
fr_range = np.linspace(0, 2 * f0, 81)
replacement_cost = 10000
price_per_kWh = 0.15
sigma_noise = 0.00001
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
                f_prob = calc_failure(f[t - 1], t, T, u_t, x_t, design) + noise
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
    return failures[:, 1:], seasonal_power[:, 1:], reward[:, 1:]

# Load designs and policies
data1 = np.load('results_rccd.npz')
design1 = data1['best_design']
policy1 = data1['best_policy']

data2 = np.load('results_sequential.npz')  # a second policy for another design
design2 = data2['best_design']
policy2 = data2['best_policy']

# Simulate both
fail1, power1, reward1 = simulate(design1, policy1)
fail2, power2, reward2 = simulate(design2, policy2)

season_range = time[1:]
offset = 0.15  # visual spacing between boxes

fig, axs = plt.subplots(1, 3, figsize=(18, 6))

# Failures per season
axs[0].boxplot(fail1, positions=season_range - offset, widths=0.25,
               patch_artist=True, showfliers=False,
               boxprops=dict(facecolor='C0'), medianprops=dict(color='black'))
axs[0].boxplot(fail2, positions=season_range + offset, widths=0.25,
               patch_artist=True, showfliers=False,
               boxprops=dict(facecolor='C1'), medianprops=dict(color='black'))
axs[0].set_title("Turbine Failures per Season")
axs[0].set_ylabel("Failed Turbines")

# Power generation per season
axs[1].boxplot(power1, positions=season_range - offset, widths=0.25,
               patch_artist=True, showfliers=False,
               boxprops=dict(facecolor='C0'), medianprops=dict(color='black'))
axs[1].boxplot(power2, positions=season_range + offset, widths=0.25,
               patch_artist=True, showfliers=False,
               boxprops=dict(facecolor='C1'), medianprops=dict(color='black'))
axs[1].set_title("Power Generation per Season")
axs[1].set_ylabel("Power (kWh)")

# Reward per season
axs[2].boxplot(reward1, positions=season_range - offset, widths=0.25,
               patch_artist=True, showfliers=False,
               boxprops=dict(facecolor='C0'), medianprops=dict(color='black'))
axs[2].boxplot(reward2, positions=season_range + offset, widths=0.25,
               patch_artist=True, showfliers=False,
               boxprops=dict(facecolor='C1'), medianprops=dict(color='black'))
axs[2].set_title("Reward per Season")
axs[2].set_ylabel("Reward ($)")

# Shared x-ticks centered between both designs
for ax in axs:
    ax.set_xticks(season_range)
    ax.set_xticklabels([str(s) for s in season_range])
    ax.set_xlabel("Season")
    ax.grid(True)

# Shared legend
axs[0].legend(["Design 1", "Design 2"], loc="upper right")

plt.tight_layout()
plt.show()

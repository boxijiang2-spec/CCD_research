# Re-import necessary libraries after reset
import numpy as np
import matplotlib.pyplot as plt

# Parameters
T = 21
time = np.arange(T + 1)
f0 = 0.02
num_paths = 20
sigma_noise = 0.001
a, b = 0.2, 0.1  # decay parameters
c, d = 0.05, 0.15  # growth parameters
t_m = T / 2
beta_x = 0.5
beta_u = 0.5
x0 = 7   # rated speed
u0 = 600  # rated load

# Sample input profiles
u_series = np.ones(T + 1)   *600                    # varying load
x_series = np.ones(T+1) * 7

# Simulate trajectories
trajectories = np.zeros((num_paths, T + 1))
trajectories[:, 0] = f0

for i in range(num_paths):
    for t in range(1, T + 1):
        norm_x = (x_series[t] / x0)**2.6
        norm_u = (u_series[t] / u0)**2.4
        decay = a * np.exp(-b * t) * (1 - beta_x * (norm_x - 1))
        growth = c * np.exp(d * (t - t_m)) * (1 + beta_u * (norm_u - 1))
        update_factor = 1 - decay + growth
        noise = np.random.normal(0, sigma_noise)
        trajectories[i, t] = max(trajectories[i, t-1] * update_factor + noise, 0.0001)

# Statistics
mean_f = np.mean(trajectories, axis=0)
std_f = np.std(trajectories, axis=0)

# Plot
plt.figure(figsize=(4, 2.5))  # IEEE figures are typically smaller and more compact
# --- Plot mean and shaded ±1σ band ---
plt.plot(time, mean_f, label="Mean Failure Rate", color="black", linewidth=1.2)
plt.fill_between(time, mean_f - std_f, mean_f + std_f,
                 color="gray", alpha=0.4, label=r"$\pm 1\,\sigma$")

# --- Axis labels ---
plt.xlabel("Seasons", fontsize=10)
plt.ylabel(r"Failure Rate $f_{r,t}$", fontsize=10)

# --- Tick labels ---
plt.xticks(fontsize=8)
plt.yticks(fontsize=8)

# --- Grid styling ---
plt.grid(True, which='both', linestyle='--', linewidth=0.4, alpha=0.6)

# --- Legend styling ---
plt.legend(fontsize=8, frameon=False, loc='upper right')

# --- Layout and export ---
plt.tight_layout()
plt.savefig("failure_rate.png", dpi=600, bbox_inches='tight')  # Recommended for publication
# Optional PNG for internal use
# plt.savefig("failure_rate.png", dpi=600, bbox_inches='tight')

plt.show()
import numpy as np
import matplotlib.pyplot as plt

# Parameters
T = 20
time = np.arange(T + 1)
f0 = 0.025
num_paths = 20
sigma_noise = 0.002
alpha1 = 0.055
alpha2 = 0.060
t_m = 6

# Simulate stochastic exponential failure rate
trajectories = np.zeros((num_paths, T + 1))
trajectories[:, 0] = f0

for i in range(num_paths):
    for t in range(1, T + 1):
        decay = 0.5 * np.exp(-alpha1 * t)
        growth = 0.5 * np.exp(alpha2 * (t - t_m))
        update_factor = decay + growth
        noise = np.random.normal(0, sigma_noise)
        trajectories[i, t] = max(trajectories[i, t - 1] * update_factor + noise, 0.001)

# Mean and std
mean_f = np.mean(trajectories, axis=0)
std_f = np.std(trajectories, axis=0)

# Deterministic reference (no noise)
f_deterministic = np.zeros(T + 1)
f_deterministic[0] = f0
for t in range(1, T + 1):
    decay = 0.5 * np.exp(-alpha1 * t)
    growth = 0.5 * np.exp(alpha2 * (t - t_m))
    update_factor = decay + growth
    f_deterministic[t] = max(f_deterministic[t - 1] * update_factor, 0.0001)

# Plot
plt.figure(figsize=(10, 5))
plt.plot(time, mean_f, label='Mean Failure Rate (Stochastic)', color='purple')
plt.fill_between(time, mean_f - std_f, mean_f + std_f, color='violet', alpha=0.3, label='±1 Std Dev')
plt.plot(time, f_deterministic, 'k--', label='Deterministic (No Noise)')
plt.xlabel('Time Step')
plt.ylabel('Failure Rate')
plt.title('Bathtub-Shaped Failure Rate via Exponential Update')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

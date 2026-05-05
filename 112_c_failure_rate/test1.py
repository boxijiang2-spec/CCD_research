import numpy as np
import matplotlib.pyplot as plt

# Parameters
T = 21
time = np.arange(T + 1)
f0 = 0.02
num_paths = 20
sigma_noise = 0.001
a, b = 0.2, 0.1
c, d = 0.05, 0.15
t_m = T / 2

# Simulate trajectories
trajectories = np.zeros((num_paths, T + 1))
trajectories[:, 0] = f0

for i in range(num_paths):
    for t in range(1, T + 1):
        decay_term = a * np.exp(-b * t)*(1)
        growth_term = c * np.exp(d * (t - t_m))
        update_factor = 1 - decay_term + growth_term
        noise = np.random.normal(0, sigma_noise)
        trajectories[i, t] = max(trajectories[i, t-1] * update_factor + noise, 0.0001)

# Statistics
mean_f = np.mean(trajectories, axis=0)
std_f = np.std(trajectories, axis=0)

# Deterministic version
f_det = np.zeros(T + 1)
f_det[0] = f0
for t in range(1, T + 1):
    decay_term = a * np.exp(-b * t)
    growth_term = c * np.exp(d * (t - t_m))
    update_factor = 1 - decay_term + growth_term
    f_det[t] = max(f_det[t-1] * update_factor, 0.0001)

# Plot
plt.figure(figsize=(10, 5))
plt.plot(time, mean_f, label="Mean Failure Rate", color="green")
plt.fill_between(time, mean_f - std_f, mean_f + std_f, alpha=0.3, color="lightgreen", label="±1 std")
# plt.plot(time, mean_f, label="Mean Failure Rate", color="teal")
# plt.fill_between(time, mean_f - std_f, mean_f + std_f, alpha=0.3, color="lightseagreen", label="±1 std")
# plt.plot(time, f_det, 'k--', label="Deterministic Trajectory")
plt.xlabel("Seasons")
plt.ylabel("Failure Rate")
plt.title("Bathtub Failure Rate via Alternative Exponential Update")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()




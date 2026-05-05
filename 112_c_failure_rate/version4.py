# Re-import necessary libraries after kernel reset
import numpy as np
import matplotlib.pyplot as plt

# Re-simulate the bathtub shape using a dynamic process: f_t depends on f_{t-1}
T = 21
time = np.arange(T + 1)

# Initialize parameters for dynamic update
f0 = 0.02  # starting failure rate
num_paths = 20
sigma_noise = 0.0015

# Time-dependent coefficients for decay and growth

bathtub_trajectories_dyn = np.zeros((num_paths, T + 1))
bathtub_trajectories_dyn[:, 0] = f0

# Hyper 

for i in range(num_paths):
    for t in range(T):
        ft_prev = bathtub_trajectories_dyn[i, t]
        noise = np.random.normal(0, sigma_noise)

        if t <= 7:
            ft = ft_prev - 0.001 + noise  # decreasing phase
        elif 7 < t <= 14:
            ft = ft_prev + noise  # approximately constant
        else:
            ft = ft_prev + 0.001 + noise  # increasing phase

        # Prevent negative failure rates
        bathtub_trajectories_dyn[i, t + 1] = max(ft, 0.0001)

# Compute statistics
mean_dyn = np.mean(bathtub_trajectories_dyn, axis=0)
std_dyn = np.std(bathtub_trajectories_dyn, axis=0)

# Plot the dynamic bathtub-shaped failure rate
plt.figure(figsize=(10, 5))
plt.plot(time, mean_dyn, label='mean', color='green', linewidth=2)
plt.fill_between(time, mean_dyn - std_dyn, mean_dyn + std_dyn, color='lightgreen', alpha=0.4, label='±1 std')
plt.xlabel('Seasons')
plt.ylabel('Failure Rate')
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.show()

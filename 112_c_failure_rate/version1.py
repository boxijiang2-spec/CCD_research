import numpy as np
import matplotlib.pyplot as plt

# Set seed for reproducibility
np.random.seed(42)

# Time settings
T = 30
time = np.arange(T + 1)

# Parameters for the stochastic process
f0 = 0.01  # initial failure rate
alpha = 0.9  # memory factor
beta = 0.001  # load/design-induced increase
sigma = 0.002  # noise standard deviation

# Generate multiple stochastic trajectories
num_paths = 20
trajectories = np.zeros((num_paths, T + 1))
trajectories[:, 0] = f0

for i in range(num_paths):
    for t in range(T):
        noise = np.random.normal(0, sigma)
        trajectories[i, t + 1] = alpha * trajectories[i, t] + beta + noise

# Calculate mean and std across trajectories
mean_f = np.mean(trajectories, axis=0)
std_f = np.std(trajectories, axis=0)

# Plot 2: Confidence interval plot
plt.figure(figsize=(10, 5))
plt.plot(time, mean_f, label='Mean Failure Rate', color='blue', linewidth=2)
plt.fill_between(time, mean_f - std_f, mean_f + std_f, color='blue', alpha=0.3, label='±1 Std Dev')
plt.xlabel('Time Step')
plt.ylabel('Failure Rate')
plt.title('Dynamic Stochastic Failure Rate (Mean ± Std)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# # Plot 3: Discrete-Time Transition Illustration
# fig, ax = plt.subplots(figsize=(10, 2))
# for i in range(4):
#     ax.plot([i, i + 1], [0, 0], 'k-', lw=2)
#     ax.text(i, 0.1, f"$f_{i}$", ha='center', fontsize=14)
#     ax.arrow(i + 0.5, 0.05, 0, 0.1, head_width=0.1, head_length=0.02, fc='gray', ec='gray')
#     ax.text(i + 0.5, 0.17, 'noise', ha='center', fontsize=10, color='gray')
#
# ax.axis('off')
# ax.set_title('Discrete-Time Failure Rate Transition with Stochasticity', fontsize=12)
# plt.tight_layout()
# plt.show()

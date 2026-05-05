import numpy as np
import matplotlib.pyplot as plt

# Set seed for reproducibility
np.random.seed(42)

# Define time range
T = 30
time = np.arange(T + 1)

# # Parameters for the stochastic process
# f0 = 0.01  # initial failure rate
# alpha = 0.9  # memory factor
# beta = 0.001  # load/design-induced increase
# sigma = 0.002  # noise standard deviation
#

# Define parameters for the bathtub-shaped function
A = 0.015  # amplitude of early failure decay
k = 0.2    # decay rate
C = 0.005  # constant baseline during "useful life"
D = 0.0005  # amplitude of wear-out growth
m = 0.2    # growth rate


# # Generate multiple stochastic trajectories
# num_paths = 20
# trajectories = np.zeros((num_paths, T + 1))
# trajectories[:, 0] = f0
#
# for i in range(num_paths):
#     for t in range(T):
#         noise = np.random.normal(0, sigma)
#         trajectories[i, t + 1] = alpha * trajectories[i, t] + beta + noise


# Compute bathtub-shaped failure rate
f_bathtub = A * np.exp(-k * time) + C + D * np.exp(m * (time - T/2))

# Add stochastic noise on top of the deterministic trend
num_paths = 20
sigma_noise = 0.0015
bathtub_trajectories = np.array([
    f_bathtub + np.random.normal(0, sigma_noise, size=f_bathtub.shape)
    for _ in range(num_paths)
])

# Compute mean and std across noisy trajectories
mean_bathtub = np.mean(bathtub_trajectories, axis=0)
std_bathtub = np.std(bathtub_trajectories, axis=0)

# Plot mean ± std with bathtub shape
plt.figure(figsize=(10, 5))
plt.plot(time, mean_bathtub, label='Mean Failure Rate (Bathtub)', color='darkorange', linewidth=2)
plt.fill_between(time, mean_bathtub - std_bathtub, mean_bathtub + std_bathtub,
                 color='orange', alpha=0.3, label='±1 Std Dev')
plt.xlabel('Time Step')
plt.ylabel('Failure Rate')
plt.title('Stochastic Bathtub-Shaped Failure Rate (Mean ± Std)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

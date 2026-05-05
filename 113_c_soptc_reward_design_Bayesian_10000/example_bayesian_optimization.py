import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from scipy.stats import norm

# Example: 1D function to optimize
def true_function(x):
    return np.sin(2 * x) + 0.5 * np.cos(5 * x)

# Define current known data points
X_train = np.array([[0.1], [0.2],[0.8], [1.0]])
y_train = true_function(X_train).ravel()

# Define GP surrogate model
kernel = ConstantKernel(1.0) * RBF(length_scale=0.2) + WhiteKernel(noise_level=1e-5)
gp = GaussianProcessRegressor(kernel=kernel, alpha=0.0)
gp.fit(X_train, y_train)

# Define prediction grid
X_grid = np.linspace(0, 1, 500).reshape(-1, 1)
y_pred, sigma = gp.predict(X_grid, return_std=True)

# Compute EI
y_best = np.min(y_train)
mu = y_pred
std = sigma
with np.errstate(divide='warn'):
    Z = (y_best - mu) / std
    ei = (y_best - mu) * norm.cdf(Z) + std * norm.pdf(Z)
    ei[std == 0.0] = 0.0  # avoid division by zero

# Plot
fig, axs = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={'height_ratios': [3, 1]})

# Upper plot: GP mean + uncertainty + points
axs[0].plot(X_grid, true_function(X_grid), 'r--', label='True function')
axs[0].plot(X_grid, y_pred, 'b-', label='GP mean')
axs[0].fill_between(X_grid.ravel(),
                    y_pred - 1.96 * sigma,
                    y_pred + 1.96 * sigma,
                    alpha=0.3, color='blue', label='95% CI')
axs[0].scatter(X_train, y_train, c='black', s=50, label='Sampled points')
axs[0].set_ylabel('Objective value')
axs[0].legend(loc='upper right')
axs[0].set_title('Bayesian Optimization with Expected Improvement (EI)')

# Lower plot: EI
axs[1].plot(X_grid, ei, 'g-', label='Expected Improvement (EI)')
axs[1].set_xlabel('Design variable')
axs[1].set_ylabel('EI')
axs[1].legend(loc='upper right')

# Mark the next point BO would choose (max EI)
next_idx = np.argmax(ei)
next_x = X_grid[next_idx]
next_ei = ei[next_idx]

axs[0].axvline(next_x, color='green', linestyle=':', linewidth=2)
axs[1].axvline(next_x, color='green', linestyle=':', linewidth=2)
axs[1].scatter(next_x, next_ei, c='green', s=50, label='Next sample')
axs[1].legend(loc='upper right')

plt.tight_layout()
plt.savefig('bo_ei_illustration.png', dpi=300)
plt.show()

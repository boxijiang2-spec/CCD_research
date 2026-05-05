import numpy as np
import matplotlib.pyplot as plt

# Parameters
T = 21
time = np.arange(T + 1)
f0 = 0.02
a, b = 0.2, 0.1
c, d = 0.05, 0.15
t_m = T / 2
beta_x = 0.5
beta_u = 0.5
x0 = 6
u0 = 600
sigma_noise = 0.0  # disable noise for clean comparison
design = [1, 0, 15]
beta_thickness = 0.2

# Function to simulate one trajectory with constant x, u magnitudes
def simulate_ft(x_val, u_val, design):
    f = np.zeros(T + 1)
    f[0] = f0

    # Design-based modifier (e.g., thickness penalt
    thickness = design[2]
    thickness = thickness/100
    chord = design[0]
    penalty_thickness = 1 + beta_thickness * ((0.18 / (thickness * chord)) ** 0.5 - 1)

    for t in range(1, T + 1):
        norm_x = (x_val / x0)**3.6
        norm_u = (u_val / u0)**2.6
        decay = a * np.exp(-b * t) * (1 - beta_x * (norm_x - 1))
        growth = c * np.exp(d * (t - t_m)) * (1 + beta_u * (norm_u - 1))
        update_factor = 1 - decay + growth
        f[t] = max(f[t-1] * update_factor * penalty_thickness, 0.0001)
    return f

# Different values for comparison
x_vals = [x0, x0,  x0]
u_vals = [u0, u0, 1.1 * u0]
designs = [[1, 0, 18], [1, 0, 11.8], [1.2, 0, 14]]
# Simulate and plot
plt.figure(figsize=(12, 6))

for x_val in x_vals:
    f = simulate_ft(x_val, u0, designs[0])
    plt.plot(time, f, label=f'x = {x_val:.1f}, u = {u0} (rated)')

for u_val in u_vals:
    if u_val == u0:  # skip duplicate
        continue
    f = simulate_ft(x0, u_val,designs[0])
    plt.plot(time, f, linestyle='--', label=f'x = {x0} (rated), u = {u_val:.1f}')


f = simulate_ft(x0, u0, designs[1])
plt.plot(time, f, linestyle='-.', label=f'x = {x0} (rated), u = {u0},thickness = {0.9}')

f = simulate_ft(x0, u0, designs[2])
plt.plot(time, f, linestyle='-', label=f'x = {x0} (rated), u = {u0},thickness = {1.1}')

plt.xlabel("Seasons")
plt.ylabel("Failure Rate")
plt.title("Comparison of Failure Rate Under Different x and u Magnitudes")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Enable stochastic simulation with uncertainty
sigma_noise = 0.001
num_paths = 20

# Function to simulate multiple paths and return mean ± std
def simulate_with_uncertainty(x_val, u_val):
    paths = np.zeros((num_paths, T + 1))
    paths[:, 0] = f0
    for i in range(num_paths):
        for t in range(1, T + 1):
            norm_x = (x_val / x0)**2
            norm_u = (u_val / u0)**2
            decay = a * np.exp(-b * t) * (1 - beta_x * (norm_x - 1))
            growth = c * np.exp(d * (t - t_m)) * (1 + beta_u * (norm_u - 1))
            update_factor = 1 - decay + growth
            noise = np.random.normal(0, sigma_noise)
            paths[i, t] = max(paths[i, t - 1] * update_factor + noise, 0.0001)
    mean_f = np.mean(paths, axis=0)
    std_f = np.std(paths, axis=0)
    return mean_f, std_f

# Plot with uncertainty bands
plt.figure(figsize=(12, 6))

# Compare different x values at fixed u = u0
for x_val in x_vals:
    mean_f, std_f = simulate_with_uncertainty(x_val, u0)
    plt.plot(time, mean_f, label=f'x = {x_val:.1f}, u = {u0}')
    plt.fill_between(time, mean_f - std_f, mean_f + std_f, alpha=0.2)

# Compare different u values at fixed x = x0
for u_val in u_vals:
    if u_val == u0:
        continue
    mean_f, std_f = simulate_with_uncertainty(x0, u_val)
    plt.plot(time, mean_f, linestyle='--', label=f'x = {x0}, u = {u_val:.1f}')
    plt.fill_between(time, mean_f - std_f, mean_f + std_f, alpha=0.2)

plt.xlabel("Seasons")
plt.ylabel("Failure Rate")
plt.title("Failure Rate Comparison with Uncertainty Ranges")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

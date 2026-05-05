import numpy as np
import matplotlib.pyplot as plt

# Parameters
T = 21
time = np.arange(T + 1)
f0 = 0.02
a, b = 0.2, 0.1
c, d = 0.05, 0.15
t_m = T / 2
beta_x = 0.2
u_const = 100
u0 = 100
x0 = 10
sigma_noise = 0

def simulate_ft(x_ratio, label):
    x_fixed = x0 * x_ratio
    f = np.zeros(T + 1)
    f[0] = f0
    for t in range(1, T + 1):
        norm_x = (x_fixed / x0) ** 0.6
        decay = a * np.exp(-b * t) * (1 - beta_x * (norm_x - 1))
        growth = c * np.exp(d * (t - t_m))  # No u effect for now
        update_factor = 1 - decay + growth
        f[t] = max(f[t - 1] * update_factor + sigma_noise * np.random.randn(), 0.0001)
    return f

# Simulate three cases
f_x_eq_x0 = simulate_ft(1.0, 'x = x0 (baseline)')
f_x_less = simulate_ft(0.8, 'x = 0.8 x0')
f_x_more = simulate_ft(1.2, 'x = 1.2 x0')

# Plot
plt.figure(figsize=(10, 5))
plt.plot(time, f_x_eq_x0, 'k--', label='x = x0 (baseline)')
plt.plot(time, f_x_less, 'b', label='x = 0.8 x0')
plt.plot(time, f_x_more, 'r', label='x = 1.2 x0')
plt.xlabel("Seasons")
plt.ylabel("Failure Rate")
plt.title("Effect of Rotational Speed x on Failure Rate (Normalized by x0)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

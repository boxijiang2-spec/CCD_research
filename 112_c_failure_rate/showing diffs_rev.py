import numpy as np
import matplotlib.pyplot as plt

# Parameters
T = 21
time = np.arange(T + 1)
f0 = 0.02
a, b = 0.2, 0.1
c, d = 0.05, 0.15
t_m = T / 2
beta_x = 0.6
beta_u = 0.6
omega_r = 6
u_r = 600

# Plot style for PowerPoint
plt.rcParams.update({
    'font.size': 18,
    'axes.labelsize': 18,
    'legend.fontsize': 16,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14
})

# Function to simulate trajectory
def simulate_ft(omega_val, u_val):
    f = np.zeros(T + 1)
    f[0] = f0
    for t in range(1, T + 1):
        norm_x = (omega_val / omega_r)**5.0
        norm_u = (u_val / u_r)**3.6
        decay = a * np.exp(-b * t) * (1 - beta_x * (norm_x - 1))
        growth = c * np.exp(d * (t - t_m)) * (1 + beta_u * (norm_u - 1))
        update_factor = 1 - decay + growth
        f[t] = max(f[t-1] * update_factor, 0.0001)
    return f

# Define cases and labels
cases = [
    (0.90 * omega_r, 1.00 * u_r),  # Case 1
    (1.00 * omega_r, 1.00 * u_r),  # Case 2 (black line)
    (1.00 * omega_r, 1.10 * u_r),  # Case 3
]

labels = [
    r'$\omega/\omega_0 = 0.90,\ u/u_0 = 1.00$',
    r'$\omega/\omega_0 = 1.00,\ u/u_0 = 1.00$',
    r'$\omega/\omega_0 = 1.00,\ u/u_0 = 1.10$',
]

# Plot
plt.figure(figsize=(10, 5))

for idx, ((omega_val, u_val), label) in enumerate(zip(cases, labels)):
    f = simulate_ft(omega_val, u_val)
    color = 'black' if idx == 1 else None
    linestyle = '--' if u_val > u_r else '-'
    plt.plot(time, f, label=label, linestyle=linestyle, color=color)

plt.xlabel("Seasons")
plt.ylabel("Failure Rate")
plt.grid(True)
plt.legend()
plt.tight_layout()

# Save as high-resolution PNG
plt.savefig("failure_rate_comparison.png", dpi=600)
plt.show()

import numpy as np
import matplotlib.pyplot as plt

# Adjusted again: stronger late-stage increase with k2 = 0.6
fr0 = 0.015
a1 = 0.5
a2 = 0.02
a3 = 0.6
k1 = 0.1
k2 = 0.6  # strong exponential increase for wear-out
t0 = 25

# Time steps
t_steps = 40
fr_values = np.zeros(t_steps)
fr_values[0] = fr0

# Recursive update
for t in range(1, t_steps):
    update_factor = a1 * np.exp(-k1 * t) + a2 + a3 * np.exp(k2 * (t - t0))
    fr_values[t] = fr_values[t-1] * update_factor

# Plot in IEEE style
t = np.arange(t_steps)
plt.figure(figsize=(6, 4))
plt.plot(t, fr_values, color='black', linewidth=1.5)
plt.xlabel('Time $t$', fontsize=12)
plt.ylabel('Failure Rate $f_{r,t}$', fontsize=12)
plt.grid(True, linestyle='--', linewidth=0.5)
plt.tight_layout()
plt.savefig("/mnt/data/failure_rate_recursive_bathtub_strong_rise.png", dpi=600, bbox_inches='tight')
plt.show()

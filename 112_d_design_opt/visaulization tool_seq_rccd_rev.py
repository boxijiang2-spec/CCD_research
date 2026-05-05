import numpy as np
import matplotlib.pyplot as plt

def generate_naca_airfoil(camber_pct, camber_pos_pct, thickness_pct, num_points=100):
    m = camber_pct / 100.0
    p = camber_pos_pct / 100.0
    t = thickness_pct / 100.0

    x = np.linspace(0, 1, num_points)
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)
    yc = np.where(x < p, m * x / p**2 * (2 * p - x), m * (1 - x) / (1 - p)**2 * (1 + x - 2 * p))
    theta = np.arctan(np.where(x < p, 2 * m / p**2 * (p - x), 2 * m / (1 - p)**2 * (p - x)))

    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)

    x_coords = np.concatenate([xu[::-1], xl[1:]])
    y_coords = np.concatenate([yu[::-1], yl[1:]])
    return x_coords, y_coords

# Generate airfoils
x2, y2 = generate_naca_airfoil(4.67, 40, 19)        # RCCD result – Case 1 (10,000)
x3, y3 = generate_naca_airfoil(4.84, 30.5, 14)      # Sequential result
# x4, y4 = generate_naca_airfoil(4.39, 40, 12.4)    # RCCD – Case 1,000
# x5, y5 = generate_naca_airfoil(4.72, 40, 20.92)   # RCCD – Case 100–10,000

# === IEEE-styled plot ===
plt.figure(figsize=(4, 2.5))  # Single-column figure size

plt.plot(x2, y2, label='RCCD', linestyle='-', linewidth=1.2, color='tab:blue')
plt.plot(x3, y3, label='Sequential', linestyle='--', linewidth=1.2, color='tab:green')
# plt.plot(x4, y4, linestyle='--', label='RCCD-Case2', linewidth=1.2, color='tab:red')
# plt.plot(x5, y5, linestyle='--', label='RCCD-Case3', linewidth=1.2, color='tab:orange')

plt.xlabel('Chordwise Position', fontsize=9)
plt.ylabel('Vertical Height', fontsize=9)
plt.xticks(fontsize=8)
plt.yticks(fontsize=8)

plt.axis('equal')
plt.grid(True, linestyle='--', linewidth=0.4, alpha=0.6)
plt.legend(fontsize=8, loc='upper right', frameon=False)

plt.tight_layout()
plt.savefig("foil_optimization.png", dpi=600, bbox_inches='tight')  # Preferred for publication
# plt.savefig("foil_optimization.png", dpi=600, bbox_inches='tight')    # Optional high-res image
plt.show()

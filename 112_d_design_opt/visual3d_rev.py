import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def generate_airfoil(num_points=100):
    x = np.linspace(0, 1, num_points)
    t = 0.12
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2 +
                  0.2843 * x**3 - 0.1015 * x**4)
    xu = x
    yu = yt
    xl = x
    yl = -yt
    x_coords = np.concatenate([xu[::-1], xl[1:]])
    y_coords = np.concatenate([yu[::-1], yl[1:]])
    return x_coords - 0.5, y_coords

def generate_blade_surface(r, chord, theta_array, x_af, y_af):
    num_span = len(r)
    num_chord = len(x_af)
    X, Y, Z = np.zeros((num_span, num_chord)), np.zeros((num_span, num_chord)), np.zeros((num_span, num_chord))

    for i in range(num_span):
        x_scaled = x_af * chord[i] * 3
        y_scaled = y_af * chord[i] * 3
        theta = theta_array[i]
        x_rot = x_scaled * np.cos(theta) - y_scaled * np.sin(theta)
        y_rot = x_scaled * np.sin(theta) + y_scaled * np.cos(theta)
        X[i, :] = x_rot
        Y[i, :] = y_rot
        Z[i, :] = r[i]
    return X, Y, Z

# === Geometry Parameters ===
Rtip = 1.4
rb = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
r = rb * Rtip
chordb = np.array([0.125, 0.1156, 0.1063, 0.0969, 0.0875, 0.0781, 0.0688, 0.0594, 0.05]) * Rtip

# Twist angles
thetab_deg = np.array([15, 9.5, 6.1, 3.9, 2.4, 1.5, 0.9, 0.4, 0.0]) + 5
thetac_deg = thetab_deg + 20
thetab = np.radians(thetab_deg)
thetac = np.radians(thetac_deg)

# Airfoil section
x_af, y_af = generate_airfoil()

# Generate both blade surfaces
Xb, Yb, Zb = generate_blade_surface(r, chordb, thetab, x_af, y_af)
Xc, Yc, Zc = generate_blade_surface(r, chordb, thetac, x_af, y_af)

# === Plotting ===
fig = plt.figure(figsize=(7, 4))
ax = fig.add_subplot(111, projection='3d')

# Surface from thetab
ax.plot_surface(Zb, Xb, Yb, color='lightgray', alpha=0.5, edgecolor='none')
for i in range(len(r)):
    ax.plot(Zb[i, :], Xb[i, :], Yb[i, :], color='black', linewidth=0.7)

# Outline from thetac
for i in range(len(r)):
    ax.plot(Zc[i, :], Xc[i, :], Yc[i, :], color='blue', linestyle='--', linewidth=0.8)

# === Rotation axis line ===
ax.plot([r[0], r[-1]], [0, 0], [0, 0], color='green', linestyle=':', lw=1.8)

# === Axes settings ===
ax.set_xlabel("$x$", labelpad=18)
ax.set_ylabel("$y$", labelpad=10)
ax.set_zlabel("$z$", labelpad=8)
ax.set_xticks(np.round(np.linspace(np.min(Zb), np.max(Zb), 3), 2))
ax.set_yticks(np.round(np.linspace(np.min(Xb), np.max(Xb), 3), 2))
ax.set_zticks([])
ax.set_box_aspect([1.4, 0.3, 0.15])
ax.view_init(elev=25, azim=135)
ax.grid(False)

plt.tight_layout()
plt.savefig("blade_comparison_no_legend.png", dpi=600, bbox_inches='tight')
plt.show()

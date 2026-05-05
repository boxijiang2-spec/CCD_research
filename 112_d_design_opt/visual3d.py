import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d import art3d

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

# Blade geometry parameters
Rtip = 1.4
Rb = Rtip
rb = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
r = rb * Rb
chordb = np.array([0.125, 0.1156, 0.1063, 0.0969, 0.0875, 0.0781, 0.0688, 0.0594, 0.05]) * Rb
thetab_deg = np.array([15, 9.5, 6.1, 3.9, 2.4, 1.5, 0.9, 0.4, 0.0]) + 5
thetab = thetab_deg * np.pi / 180

# Generate base airfoil
x_af, y_af = generate_airfoil()
num_span = len(r)
num_chord = len(x_af)
x_scale, y_scale = 3, 3

# Mesh arrays
X, Y, Z = np.zeros((num_span, num_chord)), np.zeros((num_span, num_chord)), np.zeros((num_span, num_chord))

for i in range(num_span):
    x_scaled = x_af * chordb[i] * x_scale
    y_scaled = y_af * chordb[i] * y_scale
    theta = thetab[i]
    x_rot = x_scaled * np.cos(theta) - y_scaled * np.sin(theta)
    y_rot = x_scaled * np.sin(theta) + y_scaled * np.cos(theta)
    X[i, :] = x_rot
    Y[i, :] = y_rot
    Z[i, :] = r[i]

# Extract LE and TE of first foil
z_le, x_le, y_le = Z[0, 0], X[0, 0], Y[0, 0]
z_te, x_te, y_te = Z[0, -1], X[0, -1], Y[0, -1]

# Plotting
fig = plt.figure(figsize=(6, 4))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(Z, X, Y, color='lightgray', alpha=0.5, edgecolor='none', linewidth=0)

# Foil outlines
for i in range(num_span):
    ax.plot(Z[i, :], X[i, :], Y[i, :], color='black', linewidth=0.8)

# Chord line (xp4)
ax.plot([z_le, z_te], [x_le, x_te], [y_le, y_te], 'r--', lw=2.0)
# ax.text((z_le + z_te)/2, (x_le + x_te)/2, max(y_le, y_te) + 0.135,
#         r'$x_{p,4}$', color='r', fontsize=11, usetex=False)

# Twist arc (xp5) near root
# theta_arc = np.linspace(0, thetab[0], 30)
# arc_radius = 0.04
# z_arc = np.full_like(theta_arc, Z[0, num_chord//2])
# x_arc = arc_radius * np.cos(theta_arc)
# y_arc = arc_radius * np.sin(theta_arc)
# ax.plot(z_arc, x_arc, y_arc, color='green', linestyle='-', lw=2.0)

# Rotation axis line along radius (xp5)
ax.plot([r[0], r[-1]], [0, 0], [0, 0], color='green', linestyle=':', lw=1.8)

# # Rotation arc around twist axis
# rotation_theta = np.linspace(0, 2 * np.pi, 100)
# rot_radius = 0.03
# z_rot_center = np.mean(r)
# x_rot = np.zeros_like(rotation_theta)
# y_rot = rot_radius * np.cos(rotation_theta)
# z_rot = z_rot_center + rot_radius * np.sin(rotation_theta)
# ax.plot(z_rot, x_rot, y_rot, color='green', linestyle='--', lw=1.8)
# ax.text(z_rot_center + 0.02, 0, + 0.1, r'$x_{p,5}$', color='green', fontsize=11)

# Rotation arc parameters
rotation_theta = np.linspace(0, 0.75 * np.pi, 100)  # single arc, not full circle
rot_radius = 0.06
z_rot_center = np.mean(r)  # Twist axis position
x_rot = np.zeros_like(rotation_theta)
y_rot = rot_radius * np.cos(rotation_theta)
z_rot = z_rot_center + rot_radius * np.sin(rotation_theta)
# Add math-style label
# ax.text(z_rot_center + 0.02, 0, 0.1, r'$x_{p,5}$', color='green', fontsize=11, usetex=False)

# Draw the arc
ax.plot(z_rot, x_rot, y_rot, color='green', linestyle='-', lw=1.8)

# Add a 3D arrow at the end of the arc to show rotation direction
# arrow_end_idx = -1
# ax.quiver(z_rot[arrow_end_idx], x_rot[arrow_end_idx], y_rot[arrow_end_idx],
#           z_rot[arrow_end_idx] - z_rot[arrow_end_idx - 1],
#           x_rot[arrow_end_idx] - x_rot[arrow_end_idx - 1],
#           y_rot[arrow_end_idx] - y_rot[arrow_end_idx - 1],
#           color='green', arrow_length_ratio=20, linewidth=2.5)

# Axes
ax.set_xlabel("$x$", labelpad=28)
ax.set_ylabel("$y$", labelpad=8)
ax.set_zlabel("$z$", labelpad=8)
ax.set_xticks(np.round(np.linspace(np.min(Z), np.max(Z), 3), 2))
ax.set_yticks(np.round(np.linspace(np.min(X), np.max(X), 3), 2))
ax.set_zticks([])

# ax.set_box_aspect([1.4, 0.3, 0.3])
# ax.view_init(elev=25, azim=135)
print(Rtip)
print(np.max(X))
print(np.max(Y))
ax.set_box_aspect([1.4, 0.3, 0.15])
# ax.set_box_aspect([Rtip, np.max(X), np.max(Y)])
ax.view_init(elev=25, azim=135)
ax.grid(False)
plt.tight_layout()

# Save high-res image
fig.savefig("blade_design_twistarc.png", dpi=600, bbox_inches='tight')
plt.show()

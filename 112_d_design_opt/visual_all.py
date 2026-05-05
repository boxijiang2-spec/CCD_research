import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
})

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
    return x_coords - 0.5, y_coords  # center at 0

# Blade and airfoil parameters
Rtip = 1.4
Rb = Rtip
rb = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
r = rb * Rb
chordb = np.array([0.125, 0.1156, 0.1063, 0.0969, 0.0875, 0.0781, 0.0688, 0.0594, 0.05]) * Rb
thetab_deg = np.array([15, 9.5, 6.1, 3.9, 2.4, 1.5, 0.9, 0.4, 0.0]) + 5
thetab = thetab_deg * np.pi / 180

# Airfoil profile
x_af, y_af = generate_airfoil()
num_span = len(r)
num_chord = len(x_af)
x_scale = 5
y_scale = 5

# 3D blade mesh arrays
X = np.zeros((num_span, num_chord))
Y = np.zeros((num_span, num_chord))
Z = np.zeros((num_span, num_chord))

for i in range(num_span):
    x_scaled = x_af * chordb[i] * x_scale
    y_scaled = y_af * chordb[i] * y_scale
    theta = thetab[i]
    x_rot = x_scaled * np.cos(theta) - y_scaled * np.sin(theta)
    y_rot = x_scaled * np.sin(theta) + y_scaled * np.cos(theta)
    X[i, :] = x_rot
    Y[i, :] = y_rot
    Z[i, :] = r[i]

# Start plotting 2 subplots for IEEE style
fig = plt.figure(figsize=(3.5, 5))  # IEEE single column width

# === Subplot 1: 2D Airfoil Annotation ===
ax1 = fig.add_subplot(2, 1, 1)
ax1.plot(x_af, y_af, 'k-', lw=1)
ax1.axhline(0, color='gray', linestyle='--', lw=0.5)

# Max camber
camber_idx = np.argmax(y_af)
x_camber_max = x_af[camber_idx]
y_camber_max = y_af[camber_idx]
ax1.plot([x_camber_max, x_camber_max], [0, y_camber_max], 'g--', lw=1)
ax1.annotate(r'$x_{p,2}$', xy=(x_camber_max + 0.02, y_camber_max / 2), color='green', fontsize=8)

# Camber position
ax1.plot([0, x_camber_max], [0, 0], 'b--', lw=1)
ax1.annotate(r'$x_{p,3}$', xy=(x_camber_max / 2 - 0.03, -0.05), color='blue', fontsize=8)

# Thickness
thick_idx = np.argmax(np.abs(y_af))
x_thick = x_af[thick_idx]
yt_max = np.abs(y_af[thick_idx])
ax1.plot([x_thick, x_thick], [-yt_max, yt_max], 'orange', linestyle='--', lw=1)
ax1.annotate(r'$x_{p,1}$', xy=(x_thick + 0.02, yt_max + 0.02), color='orange', fontsize=8)

ax1.set_aspect('equal')
ax1.set_xlabel('$x$')
ax1.set_ylabel('$y$')
ax1.set_title('2D Airfoil Design Variables')

# === Subplot 2: 3D Blade Plot ===
ax2 = fig.add_subplot(2, 1, 2, projection='3d')
ax2.plot_surface(Z, X, Y, color='lightgray', alpha=0.5, edgecolor='none', linewidth=0)
for i in range(len(r)):
    ax2.plot(Z[i, :], X[i, :], Y[i, :], color='black', linewidth=0.8)

# Annotate chord (x_{p,4}) and twist (x_{p,5})
z0 = Z[0, :]
x0 = X[0, :]
y0 = Y[0, :]
start = int(0.25 * len(z0))
end = int(0.75 * len(z0))
ax2.plot([z0[start], z0[end]], [x0[start], x0[end]], [y0[start], y0[end]], 'r--', lw=2.0)
ax2.text((z0[start] + z0[end]) / 2, (x0[start] + x0[end]) / 2, (y0[start] + y0[end]) / 2 + 0.01,
         r'$x_{p,4}$', color='r', fontsize=9)

ax2.quiver(Z[0, num_chord//2], 0, 0,
           0, X[0, num_chord//2], Y[0, num_chord//2],
           color='green', arrow_length_ratio=0.1, linewidth=2.0)
ax2.text(Z[0, num_chord//2] + 0.02, 0.03, 0.015,
         r'$x_{p,5}$', color='green', fontsize=9)

ax2.set_xlabel("$x$")
ax2.set_ylabel("$y$")
ax2.set_zlabel("$z$")
ax2.set_xticks(np.round(np.linspace(np.min(Z), np.max(Z), 3), 2))
ax2.set_yticks(np.round(np.linspace(np.min(X), np.max(X), 3), 2))
ax2.set_zticks([])
ax2.set_box_aspect([Rtip, np.max(X), np.max(Y) + 0.2])
ax2.view_init(elev=25, azim=135)
ax2.grid(False)
ax2.set_title("3D Blade Geometry")

plt.tight_layout()
plt.show()

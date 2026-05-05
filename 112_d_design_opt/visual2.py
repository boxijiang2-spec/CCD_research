import numpy as np
import matplotlib.pyplot as plt

def generate_naca_airfoil_with_parts(camber_pct, camber_pos_pct, thickness_pct, num_points=200):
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

    return xu, yu, xl, yl, x, yc, yt

# Generate airfoil
xu, yu, xl, yl, x_camber, y_camber, yt = generate_naca_airfoil_with_parts(6, 40, 12)

# Soft pastel colors
color_thickness = '#E69F00'  # soft orange
color_camber = '#009E73'     # soft green
color_camber_pos = '#0072B2' # soft blue

# IEEE plot style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
})

fig, ax = plt.subplots(figsize=(3.5, 2.5))

# Plot airfoil and camber line
ax.plot(xu, yu, 'k-', lw=1)
ax.plot(xl, yl, 'k-', lw=1)
ax.plot(x_camber, y_camber, linestyle='--', color='gray', lw=1)

# === Max Camber (x_{p,2}) ===
camber_idx = np.argmax(y_camber)
x_camber_max = x_camber[camber_idx]
y_camber_max = y_camber[camber_idx]
ax.plot([x_camber_max, x_camber_max], [0, y_camber_max], linestyle='--', color=color_camber, lw=0.8)
ax.annotate('', xy=(x_camber_max, y_camber_max), xytext=(x_camber_max, 0),
            arrowprops=dict(arrowstyle='<->', color=color_camber, lw=0.8))
ax.annotate(r'$x_{p,2}$', xy=(x_camber_max + 0.015, y_camber_max / 2),
            fontsize=8, color=color_camber, va='center')

# === Camber Position (x_{p,3}) ===
ax.plot([0, x_camber_max], [0, 0], linestyle='--', color=color_camber_pos, lw=0.8)
ax.annotate('', xy=(x_camber_max, 0), xytext=(0, 0),
            arrowprops=dict(arrowstyle='<->', color=color_camber_pos, lw=0.8))
ax.annotate(r'$x_{p,3}$', xy=(x_camber_max / 2, -0.045),
            fontsize=8, color=color_camber_pos, ha='center')

# === Chord Line with L_h (moved down) ===
y_chord_line = -0.05  # New y-position of chord line

# Draw horizontal chord line below the airfoil
ax.plot([0, 1], [y_chord_line, y_chord_line], color='black', lw=0.8, linestyle='-')

# Draw vertical connectors from leading and trailing edges
ax.plot([0, 0], [0, y_chord_line], color='black', lw=0.6, linestyle='--')
ax.plot([1, 1], [0, y_chord_line], color='black', lw=0.6, linestyle='--')

# Add arrow and label for chord length
ax.annotate('', xy=(1, y_chord_line), xytext=(0, y_chord_line),
            arrowprops=dict(arrowstyle='<->', color='black', lw=0.8))
ax.annotate(r'$L_h$', xy=(0.5, y_chord_line - 0.015), fontsize=8, ha='center', va='top')

# === Max Thickness (x_{p,1}) ===
thick_idx = np.argmax(yt)
x_thick = x_camber[thick_idx]
y_thick = y_camber[thick_idx]
yt_max = yt[thick_idx]

ax.plot([x_thick, x_thick], [y_thick - yt_max, y_thick + yt_max], linestyle='--', color=color_thickness, lw=0.8)
ax.annotate('', xy=(x_thick, y_thick + yt_max), xytext=(x_thick, y_thick - yt_max),
            arrowprops=dict(arrowstyle='<->', color=color_thickness, lw=0.8))
ax.annotate(r'$x_{p,1}$', xy=(x_thick + 0.02, y_thick + yt_max + 0.015),
            fontsize=8, color=color_thickness, va='bottom')

# Formatting
ax.set_xlabel('Chordwise Position')
ax.set_ylabel('Vertical Position')
ax.axis('equal')
ax.grid(True, linestyle='--', linewidth=0.5)
plt.tight_layout()

# Save if needed
fig.savefig("airfoil.png", dpi=600, bbox_inches='tight')

plt.show()

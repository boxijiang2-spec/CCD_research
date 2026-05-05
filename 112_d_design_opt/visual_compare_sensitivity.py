import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import Patch

def generate_airfoil_from_design(m=0.02, p=0.4, t=0.12, num_points=100):
    """Generate a 2D foil shape from camber m, camber pos p, thickness t."""
    x = np.linspace(0, 1, num_points)
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x -
                  0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)

    yc = np.zeros_like(x)
    dyc_dx = np.zeros_like(x)

    for i in range(len(x)):
        if x[i] < p and p != 0:
            yc[i] = m / p**2 * (2 * p * x[i] - x[i]**2)
            dyc_dx[i] = 2 * m / p**2 * (p - x[i])
        elif p != 0:
            yc[i] = m / (1 - p)**2 * ((1 - 2 * p) + 2 * p * x[i] - x[i]**2)
            dyc_dx[i] = 2 * m / (1 - p)**2 * (p - x[i])
        else:
            yc[i] = 0
            dyc_dx[i] = 0

    theta = np.arctan(dyc_dx)
    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)

    x_coords = np.concatenate([xu[::-1], xl[1:]])
    y_coords = np.concatenate([yu[::-1], yl[1:]])
    return x_coords , y_coords

def plot_blades(blade_designs, blade_colors=None):
    fig = plt.figure(figsize=(6.5, 3.5))  # IEEE-compatible size
    ax = fig.add_subplot(111, projection='3d')

    # Blade parameters
    Rtip = 1.4
    rb = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    r = rb * Rtip
    chordb_base = np.array([0.125, 0.1156, 0.1063, 0.0969, 0.0875,
                            0.0781, 0.0688, 0.0594, 0.05]) * Rtip
    thetab_base_deg = np.array([15, 9.5, 6.1, 3.9, 2.4, 1.5, 0.9, 0.4, 0.0])
    x_scale, y_scale = 1, 1
    num_points = 200
    num_chord = 2 * num_points - 1
    Z_offset = 0

    for blade_idx, design in enumerate(blade_designs):
        m, p, t, scale, root_pitch_deg = design
        x_af, y_af = generate_airfoil_from_design(m, p, t, num_points=num_points)

        chordb = chordb_base * scale
        thetab_deg = thetab_base_deg + root_pitch_deg
        thetab = np.radians(thetab_deg)

        X, Y, Z = np.zeros((len(r), num_chord)), np.zeros((len(r), num_chord)), np.zeros((len(r), num_chord))

        for i in range(len(r)):
            x_af_shifted = x_af - x_af[0]
            x_scaled = x_af_shifted * chordb[i] * x_scale
            y_scaled = y_af * chordb[i] * y_scale
            theta = thetab[i]

            x_rot = x_scaled * np.cos(theta) - y_scaled * np.sin(theta)
            y_rot = x_scaled * np.sin(theta) + y_scaled * np.cos(theta)

            X[i, :] = x_rot +0.2
            Y[i, :] = y_rot + Z_offset
            Z[i, :] = r[i]

        color = blade_colors[blade_idx] if blade_colors else None
        ax.plot_surface(Z, X, Y, alpha=0.65, edgecolor='none', color=color)
        for i in range(len(r)):
            ax.plot(Z[i, :], X[i, :], Y[i, :], color='k', linewidth=0.8)

        Z_offset += 0.1

    # IEEE-style axis labels
    ax.set_xlabel(r"Spanwise", labelpad=10, fontsize=9)
    ax.set_ylabel(r"Chordwise", labelpad=8, fontsize=9)
    ax.set_zlabel(r"Profile", labelpad=8, fontsize=9)
    ax.tick_params(labelsize=8)

    ax.set_yticks(np.linspace(0, 0.2, 3))  # fewer ticks
    ax.set_zticks(np.linspace(-0.05, 0.1, 4))  # fewer ticks

    ax.set_box_aspect([1.4, 0.3, 0.3])
    ax.view_init(elev=25, azim=135)
    ax.grid(False)

    # Add manual legend for blade types
    legend_elements = [
        Patch(facecolor='tab:red', edgecolor='k', label='RCCD-Case1'),
        Patch(facecolor='tab:blue', edgecolor='k', label='RCCD-Case2'),
        Patch(facecolor='tab:orange', edgecolor='k', label='RCCD-Case3'),
        Patch(facecolor='tab:green', edgecolor='k', label='Sequential')
    ]
    ax.legend(handles=legend_elements, fontsize=8, loc='lower center', frameon=False)

    plt.tight_layout()
    fig.savefig("final_design_3drev.png", dpi=600, bbox_inches='tight')
    plt.show()

# Define design cases
blade_designs = [
    (0.048, 0.40, 0.20, 1.2, -1.05),   # RCCD-case3
    (0.047, 0.40, 0.19, 1.2, -1.13),   # RCCD-case1
    (0.043, 0.40, 0.142, 1.2, -1.69),    # RCCD-case2
    (0.048, 0.30, 0.14, 0.8, -3.72)    # Sequential
]
blade_colors = ['tab:red','tab:blue', 'tab:orange','tab:green']

plot_blades(blade_designs, blade_colors)

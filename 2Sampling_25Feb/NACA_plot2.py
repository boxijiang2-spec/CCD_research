import numpy as np
import matplotlib.pyplot as plt


def generate_naca_airfoil(camber_pct, camber_pos_pct, thickness_pct, num_points=100):
    """Generates NACA airfoil coordinates with given camber, camber position, and thickness percentages."""
    m = camber_pct / 100.0  # maximum camber as a fraction of the chord
    p = camber_pos_pct / 100.0  # position of maximum camber as a fraction of the chord
    t = thickness_pct / 100.0  # maximum thickness as a fraction of the chord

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

def rotate_airfoil(x, y, angle_deg):
    """Rotates airfoil coordinates by a given angle in degrees."""
    angle_rad = np.radians(angle_deg)
    cos_angle = np.cos(angle_rad)
    sin_angle = np.sin(angle_rad)
    x_rotated = x * cos_angle - y * sin_angle
    y_rotated = x * sin_angle + y * cos_angle
    return x_rotated, y_rotated

def scale_airfoil(x, y, scale_factor):
    """Scales airfoil coordinates by a given scale factor."""
    return x * scale_factor, y * scale_factor

def plot_airfoils(airfoils, labels=None, rotations_deg=None, scale_factor=1):
    """Plots multiple airfoil geometries for comparison.
    `airfoils` is a list of tuples where each tuple contains x and y coordinates of an airfoil.
    `labels` is an optional list of labels for the airfoils.
    `rotations_deg` is a list of angles in degrees to rotate each airfoil.
    `scale_factor` is the factor by which to scale the chord length of all airfoils.
    """
    plt.figure(figsize=(10, 5))
    if rotations_deg is None:
        rotations_deg = [0] * len(airfoils)  # Default to 0 degrees rotation if not specified

    for i, ((x, y), rotation_deg) in enumerate(zip(airfoils, rotations_deg)):
        # Apply scaling
        x_scaled, y_scaled = scale_airfoil(x, y, scale_factor)
        # Apply rotation
        x_rotated, y_rotated = rotate_airfoil(x_scaled, y_scaled, rotation_deg)

        label = labels[i] if labels and len(labels) > i else f"Airfoil {i+1}"
        plt.plot(x_rotated, y_rotated, label=label)
    plt.title('Airfoil Comparison')
    plt.xlabel('Chord Position')
    plt.ylabel('Vertical Position')
    plt.axis('equal')
    plt.grid(True)
    plt.legend()
    plt.show()

# Example usage
airfoil1 = generate_naca_airfoil(6, 36, 15.0)
airfoil2 = generate_naca_airfoil(6, 36, 15.0)

plot_airfoils([(airfoil1[0], airfoil1[1]), (airfoil2[0], airfoil2[1])],
              labels=['NACA 6-36-15', 'NACA 6-36-15'],
              rotations_deg=[-15, 15],  # Rotate first airfoil by 45 degrees, second by -30 degrees
              scale_factor=1)  # Scale chord length by 1.5 times

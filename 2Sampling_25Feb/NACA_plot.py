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


def plot_airfoils(airfoils, labels=None):
    """Plots multiple airfoil geometries for comparison.
    `airfoils` is a list of tuples where each tuple contains x and y coordinates of an airfoil.
    `labels` is an optional list of labels for the airfoils.
    """
    plt.figure(figsize=(10, 5))
    for i, (x, y) in enumerate(airfoils):
        label = labels[i] if labels else f"Airfoil {i+1}"
        plt.plot(x, y, label=label)
    plt.title('Airfoil Comparison')
    plt.xlabel('Chord Position')
    plt.ylabel('Vertical Position')
    plt.axis('equal')
    plt.grid(True)
    plt.legend()
    plt.show()

# Example usage
airfoil1 = generate_naca_airfoil(3, 11.0, 30.0)
airfoil2 = generate_naca_airfoil(0, 36.0, 21.0)


plot_airfoils([(airfoil1[0], airfoil1[1]), (airfoil2[0], airfoil2[1])], ['NACA 0-36-21', 'NACA 8-36-21'])

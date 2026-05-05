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

def save_airfoil(filename, x, y):
    """Saves airfoil coordinates to a file."""
    with open(filename, 'w') as f:
        for xi, yi in zip(x, y):
            f.write(f"{xi:.6f} {yi:.6f}\n")

def main(camber_pct, camber_pos_pct, thickness_pct):
    x, y = generate_naca_airfoil(camber_pct, camber_pos_pct, thickness_pct)
    filename = f"NACA_{camber_pct:.1f}_{camber_pos_pct:.1f}_{thickness_pct:.1f}.dat"
    save_airfoil(filename, x, y)
    plt.figure()
    plt.plot(x, y)
    plt.title(f'NACA Airfoil {camber_pct:.1f}% Camber, {camber_pos_pct:.1f}% Position, {thickness_pct:.1f}% Thickness')
    plt.axis('equal')
    plt.grid(True)
    plt.show()

# Example usage: 2% camber, 40% camber position, 12.6% thickness
# main(6, 38.0, 15)
x1, y1 = generate_naca_airfoil(6, 38, 15)
# x2, y2 = generate_naca_airfoil(4, 25, 11)
x2, y2 = generate_naca_airfoil(9, 34.6, 5)

x3, y3 = generate_naca_airfoil(10.15, 32.7, 3.2)
plt.figure()
plt.plot(x1, y1, label='Baseline, 6-38-15')
plt.plot(x2, y2, label='RCCD, 9- 34-05')
plt.plot(x3, y3, label='Sequential, 10 -32 -03')
plt.legend()
plt.axis('equal')
plt.grid(True)
plt.show()


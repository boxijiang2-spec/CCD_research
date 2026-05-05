# Create GIF animation from the adjusted view showing full blade rotation about the radial axis

import imageio.v2 as imageio
import os

# Set output directory
output_dir = "/mnt/data/blade_rot_frames_adjusted"
os.makedirs(output_dir, exist_ok=True)

# Parameters
num_frames = 24
angle_range_deg = np.linspace(-5, 5, num_frames)
dpi = 150
filenames = []

# Regenerate frames with updated view
for frame_idx, rot_deg in enumerate(angle_range_deg):
    rot_rad = np.radians(rot_deg)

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

    # Apply global rotation
    X_rot = X * np.cos(rot_rad) - Y * np.sin(rot_rad)
    Y_rot = X * np.sin(rot_rad) + Y * np.cos(rot_rad)

    fig = plt.figure(figsize=(6, 4))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(Z, X_rot, Y_rot, color='lightgray', alpha=0.8, edgecolor='none')
    for i in range(num_span):
        ax.plot(Z[i, :], X_rot[i, :], Y_rot[i, :], color='black', linewidth=0.8)

    # Twist axis
    ax.plot([r[0], r[-1]], [0, 0], [0, 0], color='green', linestyle=':', lw=1.5)
    ax.text(0.1, -0.6, 0.22, f"{rot_deg:+.1f}°", color='green', fontsize=11)

    # View and formatting
    ax.set_xlim([0, Rtip])
    ax.set_ylim([-0.7, 0.7])
    ax.set_zlim([-0.3, 0.3])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_box_aspect([1.4, 1.2, 0.6])
    ax.view_init(elev=10, azim=-75)
    ax.axis('off')
    plt.tight_layout()

    filename = os.path.join(output_dir, f"adjusted_rot_frame_{frame_idx:03d}.png")
    fig.savefig(filename, dpi=dpi, bbox_inches='tight')
    plt.close()
    filenames.append(filename)

# Create GIF
gif_path = "/mnt/data/blade_pitch_rotation_adjusted.gif"
with imageio.get_writer(gif_path, mode='I', duration=0.1) as writer:
    for filename in filenames:
        image = imageio.imread(filename)
        writer.append_data(image)

gif_path

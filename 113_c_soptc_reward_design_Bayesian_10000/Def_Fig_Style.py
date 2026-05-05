import matplotlib.pyplot as plt

def set_figure_style():
    plt.rcParams.update({
        "font.size": 7,                 # General font size
        "font.family": "serif",          # Use serif fonts
        "axes.labelsize": 7,            # Axis label font size
        "legend.fontsize": 6,            # Legend font size
        "xtick.labelsize": 6,           # X-tick label font size
        "ytick.labelsize": 6,           # Y-tick label font size
        "axes.linewidth": 1,             # Axis line width
        "lines.linewidth": 1,          # Line width
        "lines.markersize": 2,           # Marker size
        "savefig.dpi": 300,              # DPI for saving figures
        "figure.figsize": (6, 4),        # Default figure size
        "axes.grid": False,              # Disable grid
        "text.usetex": False,            # Disable LaTeX for text
    })
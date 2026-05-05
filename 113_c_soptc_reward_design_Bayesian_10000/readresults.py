import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Load policy data
data = np.load('results_rccd_calc.npz')
policy1 = data['best_policy'][:-1, :]  # RCCD

data2 = np.load('results_sequential.npz')
policy2 = data2['best_policy'][:-1, :]  # Sequential

# Define time and failure rate axes
years = 5
seasons = 4 * years
time_steps = np.linspace(0, seasons, seasons + 1)[:-1]
f0 = 0.02
fr_range = np.linspace(0, 2 * f0, 81)

# Color scale limits
vmin = min(policy1.min(), policy2.min())
vmax = max(policy1.max(), policy2.max())

# Create figure with GridSpec for colorbar placement
fig = plt.figure(figsize=(7.2, 3.0))
gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 0.05], wspace=0.1)

# Subplot 1: RCCD
ax1 = fig.add_subplot(gs[0])
im1 = ax1.imshow(policy1.T, aspect='auto', origin='lower',
                 extent=[time_steps[0], time_steps[-1], fr_range[0], fr_range[-1]],
                 cmap='viridis', vmin=vmin, vmax=vmax)
ax1.set_title('RCCD Policy', fontsize=10)
ax1.set_xlabel('Season', fontsize=9)
ax1.set_ylabel('Failure Rate', fontsize=9)
ax1.tick_params(labelsize=8)

# Subplot 2: Sequential
ax2 = fig.add_subplot(gs[1], sharey=ax1)
im2 = ax2.imshow(policy2.T, aspect='auto', origin='lower',
                 extent=[time_steps[0], time_steps[-1], fr_range[0], fr_range[-1]],
                 cmap='viridis', vmin=vmin, vmax=vmax)
ax2.set_title('Sequential Policy', fontsize=10)
ax2.set_xlabel('Season', fontsize=9)
ax2.tick_params(labelsize=8)
plt.setp(ax2.get_yticklabels(), visible=False)

# Colorbar
cax = fig.add_subplot(gs[2])
cbar = fig.colorbar(im2, cax=cax)
cbar.set_label('Control Input $u$', fontsize=9)
cbar.ax.tick_params(labelsize=8)

# Final adjustments
plt.tight_layout()
plt.savefig("policy_comparison_ieee_corrected.pdf", bbox_inches='tight', dpi=600)
plt.show()

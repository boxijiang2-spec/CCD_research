import numpy as np
import openmdao.api as om
import pickle
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Step 1: Load the surrogate model
with open('turbinekrigingFeb25rev6.pkl', 'rb') as file:
    surrogate_model = pickle.load(file)

# Step 2: Define the SurrogateComponent
class SurrogateComponent(om.ExplicitComponent):
    def setup(self):
        self.add_input('chord', 1.0)
        self.add_input('twist', 0.0)
        self.add_input('thickness', 12.0)
        self.add_input('camber', 6.0)
        self.add_input('camber_position', 36.0)
        self.add_input('TSR', 6.0)
        self.add_output('Cp', 0.0)
        self.declare_partials('Cp', ['chord', 'twist', 'thickness', 'camber', 'camber_position', 'TSR'])

    def compute(self, inputs, outputs):
        xt = np.array([[inputs['chord'].item(), inputs['twist'].item(), inputs['thickness'].item(),
                        inputs['camber'].item(), inputs['camber_position'].item(), inputs['TSR'].item()]])
        value = surrogate_model.predict_values(xt)

        # Gradient from SMT
        gradient = []
        for i in range(6):
            deriv = surrogate_model.predict_derivatives(xt, kx=i)
            gradient.append(deriv.item())

        outputs['Cp'] = value
        self._dCp_dX = np.array(gradient)

    def compute_partials(self, inputs, partials):
        dCp_dX = self._dCp_dX
        partials['Cp', 'chord'] = dCp_dX[0]
        partials['Cp', 'twist'] = dCp_dX[1]
        partials['Cp', 'thickness'] = dCp_dX[2]
        partials['Cp', 'camber'] = dCp_dX[3]
        partials['Cp', 'camber_position'] = dCp_dX[4]
        partials['Cp', 'TSR'] = dCp_dX[5]

# Step 3: Multiple runs
N_runs = 10
bounds = np.array([
    [0.7, 1.3],
    [-4.5, 4.5],
    [10, 26],
    [3, 8],
    [15, 38],
    [3, 8]
])
refs = np.array([1.0, 1.0, 20.0, 5.0, 30.0, 6.0])

initial_points = []
final_points = []
final_objectives = []

for run_idx in range(N_runs):
    print(f"\n=== Run {run_idx+1}/{N_runs} ===")

    init_point = np.random.uniform(bounds[:,0], bounds[:,1])
    initial_points.append(init_point)

    # Setup problem
    prob = om.Problem()
    model = prob.model
    model.add_subsystem('comp', SurrogateComponent(), promotes=['*'])

    # Design vars with scaling
    model.add_design_var('chord', lower=0.8, upper=1.2, ref=1.0)
    model.add_design_var('twist', lower=-5, upper=5, ref=1.0)
    model.add_design_var('thickness', lower=12, upper=25, ref=20.0)
    model.add_design_var('camber', lower=3, upper=7, ref=5.0)
    model.add_design_var('camber_position', lower=18, upper=40, ref=30.0)
    model.add_design_var('TSR', lower=3.5, upper=8, ref=6.0)

    model.add_objective('Cp', scaler=-1)

    prob.driver = om.ScipyOptimizeDriver()
    prob.driver.options['optimizer'] = 'SLSQP'

    prob.setup()

    # Set initial values
    prob.set_val('chord', init_point[0])
    prob.set_val('twist', init_point[1])
    prob.set_val('thickness', init_point[2])
    prob.set_val('camber', init_point[3])
    prob.set_val('camber_position', init_point[4])
    prob.set_val('TSR', init_point[5])

    # Run optimization
    prob.run_driver()

    # Collect final point and objective
    final_point = np.array([
        prob.get_val('chord').item(),
        prob.get_val('twist').item(),
        prob.get_val('thickness').item(),
        prob.get_val('camber').item(),
        prob.get_val('camber_position').item(),
        prob.get_val('TSR').item()
    ])
    final_points.append(final_point)
    final_objectives.append(prob.get_val('Cp'))

# Step 4: Analyze results
initial_points = np.array(initial_points)
final_points = np.array(final_points)
final_objectives = np.array(final_objectives)

# Scale designs
scaled_initial = initial_points / refs
scaled_final = final_points / refs



# # Compute Euclidean distances
# distances = np.linalg.norm(scaled_final - scaled_initial, axis=1)
#
# # Print distances and objectives
# for i, d in enumerate(distances):
#     print(f"Run {i+1}: Distance = {d:.4f}, Final Cp = {final_objectives[i][0]:.5f}")

# Step 5: Plot
colors = plt.cm.tab10(np.linspace(0, 1, N_runs))

# Stack initial + final points for PCA
all_points = np.vstack([scaled_initial, scaled_final])

# Perform PCA
pca = PCA(n_components=2)
pca_proj = pca.fit_transform(all_points)

# Split back to initial / final
proj_initial = pca_proj[:N_runs]
proj_final = pca_proj[N_runs:]

# Plot
plt.figure(figsize=(8,6))
for i in range(N_runs):
    plt.scatter(proj_initial[i,0], proj_initial[i,1], color=colors[i], marker='o', s=80, label=f'Run {i+1} start' if i==0 else "")
    plt.scatter(proj_final[i,0], proj_final[i,1], color=colors[i], marker='*', s=120, label=f'Run {i+1} final' if i==0 else "")
    plt.plot([proj_initial[i,0], proj_final[i,0]], [proj_initial[i,1], proj_final[i,1]], color=colors[i], linestyle='--')

plt.xlabel('PCA 1')
plt.ylabel('PCA 2')
plt.title('Optimization paths in PCA space')
plt.legend()
plt.grid()
plt.savefig('PCA analysis.png', dpi=600)
plt.show()

# Flatten final_objectives:
final_objectives_flat = final_objectives.flatten()

# Find index of best Cp:
best_idx = np.argmax(final_objectives_flat)

# Extract best design:
best_design = final_points[best_idx, :]

print(f"\nBest design found (Run {best_idx+1}):")
print("Design variables (chord, twist, thickness, camber, camber_position, TSR):")
print(best_design)
print(f"Best Cp: {final_objectives_flat[best_idx]:.5f}")

# Use best design → fix first 5 variables
chord, twist, thickness, camber, camber_position, _ = best_design

# Define TSR range:
TSR_range = np.linspace(3.0, 9.0, 50)

# Evaluate Cp vs TSR:
Cp_values = []

for TSR_val in TSR_range:
    xt = np.array([[chord, twist, thickness, camber, camber_position, TSR_val]])
    Cp_val = surrogate_model.predict_values(xt)
    Cp_values.append(Cp_val.item())  # Convert to scalar

# Plot:
plt.figure(figsize=(8,6))
plt.plot(TSR_range, Cp_values, '-o')
plt.xlabel('Tip Speed Ratio (TSR)')
plt.ylabel('Power Coefficient (Cp)')
plt.title('Cp vs. TSR for Best Design')
plt.grid()
plt.tight_layout()
plt.savefig('Cp_vs_TSR_best_design.png', dpi=300)
plt.show()
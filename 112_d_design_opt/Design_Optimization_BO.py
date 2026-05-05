import numpy as np
import pickle
import matplotlib.pyplot as plt
import pandas as pd
from skopt import Optimizer
from skopt.space import Real

# === Load surrogate model ===
with open('turbinekrigingFeb25rev6.pkl', 'rb') as file:
    surrogate_model = pickle.load(file)

# === Design space ===
design_space = [
    Real(0.8, 1.2, name='chord'),
    Real(-5, 5, name='twist'),
    Real(12, 25, name='thickness'),
    Real(3, 7, name='camber'),
    Real(18, 40, name='camber_position'),
    Real(3, 8, name='TSR'),
]


# === Objective function ===
def objective(x):
    xt = np.array([x])
    return -surrogate_model.predict_values(xt)[0][0]  # Maximize Cp


# === Create optimizer ===
opt = Optimizer(dimensions=design_space, acq_func="EI", random_state=42)

# === Early stopping settings ===
max_iters = 100
epsilon = 1e-4  # Minimum improvement to be considered progress
patience = 10  # Max number of non-improving iterations
wait = 0  # Counter for non-improving steps

# === Track history ===
X = []
Y = []
best_so_far = float("inf")

for i in range(max_iters):
    x_next = opt.ask()
    y_next = objective(x_next)

    opt.tell(x_next, y_next)

    X.append(x_next)
    Y.append(y_next)

    if y_next < best_so_far - epsilon:
        best_so_far = y_next
        wait = 0
    else:
        wait += 1

    print(f"Iter {i + 1:>3}: Cp = {-y_next:.5f}, Best = {-best_so_far:.5f}, Wait = {wait}")

    if wait >= patience:
        print(f"Early stopping at iteration {i + 1} due to lack of improvement.")
        break

# === Save and plot ===
cp_vals = -np.array(Y)
df = pd.DataFrame(X, columns=[dim.name for dim in design_space])
df.insert(0, 'iteration', np.arange(1, len(cp_vals) + 1))
df['Cp'] = cp_vals
df.to_csv("bo_cp_history_earlystop.csv", index=False)

plt.figure()
plt.plot(cp_vals, marker='o')
plt.xlabel("Iteration")
plt.ylabel("Cp")
plt.title("BO Convergence with Early Stopping")
plt.grid()
plt.tight_layout()
plt.savefig("bo_cp_convergence_earlystop.png", dpi=300)

# === Save optimized result ===
best_idx = np.argmin(Y)  # Y stores -Cp, so smaller is better
best_design = X[best_idx]
best_cp = -Y[best_idx]

# Save as compressed file
np.savez("bo_best_result_earlystop.npz", best_design=best_design, best_cp=best_cp)

# Also print result
print("\nBest design found:")
for name, val in zip([dim.name for dim in design_space], best_design):
    print(f"{name:>16}: {val:.4f}")
print(f"Maximized Cp: {best_cp:.6f}")


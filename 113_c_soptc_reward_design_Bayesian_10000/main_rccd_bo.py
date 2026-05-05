# Install first if needed:
# pip install scikit-optimize

import os
import time
import numpy as np
import matplotlib.pyplot as plt
from Compu_TSR_Load_Speed import calculate_steady_state_lambda
from From_Surro_To_Param import Design_to_param
from failure_rate_calc import calc_failure
from cost_model import calc_cost

from skopt import gp_minimize
from skopt.space import Real
from skopt.utils import use_named_args

# Record the start time
start_time = time.time()

# Define the seasons
years = 5
seasons = 4 * years
num_timestep = seasons + 1
time_steps = np.linspace(0, seasons, num_timestep)
T = time_steps[-1]

# Define the control load
k_range = np.linspace(12, 32, 101)

# Define flow velocity history profile
mu_months = np.ones_like(time_steps) * 1.4

# Define the states
f0 = 0.02
fr_range = np.linspace(0, 2 * f0, 81)

# Dynamic programming inner loop
def backward_induction(design, coeffs, gamma=1):
    V = np.zeros((num_timestep, len(fr_range)))
    policy = 10 * np.ones((num_timestep, len(fr_range)))
    for t in range(num_timestep - 2, -1, -1):
        flow = mu_months[t]
        for i, fr in enumerate(fr_range):
            for kq in k_range:
                lam, omega, u = calculate_steady_state_lambda(kq, coeffs, flow, r=1.4, rho=1025)
                power = omega * u
                f0_next = calc_failure(fr, t, T, u, omega, design)
                next_f_index = np.argmin(np.abs(fr_range - f0_next))
                reward, _, _ = calc_cost(f0_next, power)
                value = reward + gamma * V[t + 1, next_f_index]
                if value > V[t, i]:
                    policy[t, i] = kq
                    V[t, i] = value
    return policy, V

# Define design space for BO
design_space = [
    Real(0.8, 1.2, name='chord_scale'),
    Real(-5, 5, name='twist_angle'),
    Real(12.0, 25.0, name='thickness'),
    Real(3.0, 7.0, name='camber'),
    Real(18.0, 40.0, name='camber_position')
]

# Define the objective function for BO
@use_named_args(design_space)
def objective(chord_scale, twist_angle,thickness, camber, camber_position):
    design = [chord_scale, twist_angle, thickness,camber, camber_position]
    predicted_cp, coeffdesign = Design_to_param(design)
    optimal_policy, Vresult = backward_induction(design, coeffdesign)
    totalminusreward = -1 * Vresult[0, 41] # Starting failure index
    print(f"Design: {design} → Objective: {totalminusreward}")
    return totalminusreward

# Run BO
res = gp_minimize(
    func=objective,
    dimensions=design_space,
    acq_func='EI',          # Expected Improvement
    n_calls=100,             # Number of total BO iterations (adjustable)
    n_random_starts=30,      # How many initial random samples
    random_state=42
)

# Extract best design
best_design = res.x
print("Best design:", best_design)
print("Best objective value:", res.fun)

# Run final backward_induction on best design
predicted_cp, best_coeffdesign = Design_to_param(best_design)
best_policy, Vbest = backward_induction(best_design, best_coeffdesign)

# Example output
kq = best_policy[0, 0]
lam, omega, u = calculate_steady_state_lambda(kq, best_coeffdesign, 1.4, r=1.4, rho=1025)
print(omega * u)
print(omega)
print(lam)
print(u)
print(kq)

# Save results
np.savez('results_rccd_bo.npz',
         best_design=best_design,
         best_coeffdesign=best_coeffdesign,
         best_policy=best_policy,
         Vbest=Vbest)

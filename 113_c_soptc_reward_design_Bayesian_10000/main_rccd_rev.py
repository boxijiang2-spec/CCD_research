import os
import time
import numpy as np
import matplotlib.pyplot as plt
from Compu_TSR_Load_Speed import calculate_steady_state_lambda
from From_Surro_To_Param import Design_to_param
from failure_rate_calc import calc_failure
from cost_model import calc_cost
from scipy.optimize import minimize

# Record the start time
start_time = time.time()

# Define the seasons
years = 5
seasons = 4 * years
num_timestep = seasons + 1
time_steps = np.linspace(0, seasons, num_timestep)
T = time_steps[-1]
print(time_steps)

# Define the control load
k_range = np.linspace(12, 32, 101)  # Discretized range of control inputs (loads)

# Define flow velocity history profile
mu_months = np.ones_like(time_steps) * 1.4

# Define the states
f0 = 0.02
fr_range = np.linspace(0, 2 * f0, 81)


# Using a deterministic filing for now
def backward_induction(design, coeffs, gamma=1):
    V = np.zeros((num_timestep, len(fr_range)))
    policy = 10 * np.ones((num_timestep, len(fr_range)))
    for t in range(num_timestep - 2, -1, -1):
        # 18,...0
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



def design_optimization(initial_design2):
    def objective(design):
        predicted_cp, coeffdesign = Design_to_param(design)
        optimal_policy, Vresult = backward_induction(design, coeffdesign)
        totalminusreward = -1 * Vresult[0, 41] # Find the starting failure
        return totalminusreward

    def callback(xk):
        current_obj = objective(xk)
        print(f"Current design: {xk}, Objective function value: {current_obj}")

    result = minimize(objective, initial_design2, method='SLSQP',
                      bounds=[(0.8, 1.2), (-4.5, 4.5), (12, 28), (3, 7), (25, 40)],
                      options={'maxiter': 2000, 'ftol': 1e-7, 'disp': True}, callback=callback)


    return result

initial_design = [1.0, 0.0, 15.0, 3.0, 25.0] # Chord length_ratio, Twist angle,

policy = 10 * np.ones((int(len(time_steps)), int(len(fr_range))))

# Design Optimization

# Best_design
## Record here for best design

# best_design = [ 1.16291539 -0.55399576 13.94759847  4.94559601 26.99041469] # RCCD
# Seq_design =
result = design_optimization(initial_design)
best_design = result.x
predicted_cp, best_coeffdesign = Design_to_param(best_design)
best_policy, Vbest = backward_induction(best_design, best_coeffdesign)
kq = best_policy[0, 0]
lam, omega, u = calculate_steady_state_lambda(kq, best_coeffdesign, 1.4, r=1.4, rho=1025)
print(omega*u)
print(omega)
print(lam)
print(u)
print(kq)

print(best_design)

# Save
np.savez('results_rccd.npz',
         best_design=best_design,
         best_coeffdesign=best_coeffdesign,
         best_policy=best_policy,
         Vbest=Vbest)

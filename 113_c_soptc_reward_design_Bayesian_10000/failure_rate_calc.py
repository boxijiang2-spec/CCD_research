import numpy as np

def calc_failure(fr_prev, t, T, u, x,design):

    # Define_Parameters
    sigma_noise = 0.001
    a, b = 0.2, 0.1
    c, d = 0.05, 0.15
    t_m = T / 2
    beta_x = 0.5
    beta_u = 0.5
    beta_thickness = 0.4  # sensitivity to thin foils


    u0 = 600
    x0 = 6

    # Design-based modifier (e.g., thickness penalty)
    thickness = design[2]
    thickness = thickness/100
    chord = design[0]
    th = thickness * chord
    penalty_thickness = 1 + beta_thickness * ((0.18 / th) ** 0.5 - 1)

    norm_x = (x / x0) ** 3.6
    norm_u = (u / u0) ** 2.6

    # Calculate_update
    decay_term = a * np.exp(-b * t) * (1 - beta_x * (norm_x - 1))
    growth_term = c * np.exp(d * (t - t_m)) * (1 + beta_u * (norm_u - 1))
    update_factor = 1 - decay_term + growth_term
    fr_next = max(fr_prev * update_factor* penalty_thickness, 0.002) # To avoid 0

    return fr_next
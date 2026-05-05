import numpy as np
from scipy.optimize import fsolve
from From_Surro_To_Param import Design_to_param
import matplotlib.pyplot as plt

def calculate_steady_state_lambda(k, coeffs, v, r=1.4, rho=1025):
    """
    Calculate the steady-state TSR (lambda), turbine speed (omega), and control load (u)
    under feedback control u = k * omega^2.

    Parameters:
        k (float): Feedback control coefficient.
        coeffs (list): Polynomial coefficients for Cq(lambda), highest power first.
        v (float): Flow speed (m/s).
        r (float): Turbine radius (m).
        rho (float): Water density (kg/m^3).

    Returns:
        lambda_steady (float): Steady-state TSR.
        omega_steady (float): Steady-state rotational speed (rad/s).
        u_steady (float): Steady-state control load (Nm).
    """
    A = np.pi * r**2
    c = (2 * k ) / (rho * A * r**3)  # from torque-load balance

    # Residual function to solve: Cq(lambda) - c * lambda^2 = 0
    def residual(lambda_tsr):
        cq = np.polyval(coeffs, lambda_tsr)
        return cq - c * lambda_tsr**2

    # Solve for lambda using initial guess (around optimal TSR)
    lambda_guess = 5
    lambda_steady = fsolve(residual, lambda_guess)[0]

    # Calculate omega and u
    omega_steady = lambda_steady * v / r
    u_steady = k * omega_steady**2

    return lambda_steady, omega_steady, u_steady


# Example usage
if __name__ == "__main__":
    k = 15 # Feedback control coefficient
    design = [1, 0, 15, 3, 35]
    predicted_cp, coeffs = Design_to_param(design)
    # coeffs = [-2.94170837e-05,  1.11215098e-03, -1.47526139e-02,  7.06901712e-02, -1.98139110e-02]
    v = 1.4  # Flow speed (m/s)
    r = 1.4  # Turbine radius (m)

    lam, omega, u = calculate_steady_state_lambda(k, coeffs, v, r, rho=1025)
    print(f"Steady-State TSR: {lam:.4f}")
    print(f"Steady-State Turbine Velocity (omega): {omega:.4f} rad/s")
    print(f"Steady-State Control Load (u): {u:.4f} Nm")


    residual = k * omega * omega - u
    print('residual=', residual)

    rho =1025

    lambda_range = np.linspace(2, 8, 500)
    cq_vals = np.polyval(coeffs, lambda_range)* 0.5* 1025 * np.pi * (r**2) * (v**2) * r

    kk = k* lambda_range * lambda_range

    residuals = cq_vals

    plt.plot(lambda_range, residuals)
    plt.plot(lambda_range, kk)
    plt.axhline(0, color='gray', linestyle='--')
    plt.xlabel('TSR (lambda)')
    plt.ylabel('Cq(lambda) - c * lambda^2')
    plt.title('Residual in TSR Space')
    plt.grid(True)
    plt.show()

    lambda_range = np.linspace(1, 12, 500)
    cq_vals = np.polyval(coeffs, lambda_range)
    c = (2 * k) / (np.pi * r ** 2 * rho * r ** 3)  # = 2k / (rho A R^3)

    residuals = cq_vals - c * lambda_range ** 2

    plt.plot(lambda_range, residuals)
    plt.axhline(0, color='gray', linestyle='--')
    plt.xlabel('TSR (lambda)')
    plt.ylabel('Cq(lambda) - c * lambda^2')
    plt.title('Residual in TSR Space')
    plt.grid(True)
    plt.show()



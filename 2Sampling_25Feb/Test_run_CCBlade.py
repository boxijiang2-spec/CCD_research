import numpy as np
from math import pi
import matplotlib.pyplot as plt
from ccblade import CCAirfoil, CCBlade

def run_CCBlade(input_filename, chordi, twisti, tsri):

    Rtip = 1.4
    Rhub = Rtip / 10

    Rb = Rtip
    rb = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    r = rb * Rb

    # Bhaj. turbine data
    chordb = np.array([0.125, 0.1156, 0.1063, 0.0969, 0.0875, 0.0781, 0.0688, 0.0594, 0.05])
    chordb = chordb * Rb
    thetab = np.array([15, 9.5, 6.1, 3.9, 2.4, 1.5, 0.9, 0.4, 0.0])
    thetab = thetab + 5

    # Tested turbine value
    chord = chordb * chordi
    theta = thetab + twisti
    print(chord)
    print(theta)

    # Parameter
    n = 9
    B = 3  # number of blades
    tilt = 0
    precone = 0
    yaw = 0.0
    nSector = 8  # azimuthal discretization
    # atmosphere
    rho = 1025
    mu = 0.00109

    afinit = CCAirfoil.initFromAerodynFile  # just for shorthand
    af = [0] * len(r)
    airfoil_types = [0] * 1
    airfoil_types[0] = afinit(input_filename)
    af_idx = np.zeros(n)  # for simplification
    af_idx = af_idx.astype(int)
    af = [0] * len(r)
    for i in range(len(r)):
        af[i] = airfoil_types[af_idx[i]]
    # for i in range(len(r)):
    #     af[i] = afinit(input_filename)

    # create CCBlade object
    rotor = CCBlade(r, chord, theta, af, Rhub, Rtip, B, rho, mu,
                    precone, tilt, yaw, nSector)

    tsr = tsri * np.linspace(1, 1, 1)  # Input needs to be an np array
    Uinf = 1.7 * np.ones_like(tsr)
    Omega = Uinf * 30 / pi * tsr / Rtip

    pitch = np.zeros_like(tsr)
    azimuth = 0.0

    outputs, derivs = rotor.evaluate(Uinf, Omega, pitch, coefficients=True)
    CP = outputs['CP']

    return CP

# input_filename = 'polar_data_extended/NACA_8_312_65_ext.dat'
# chordi = 0.15
# twisti = 15
# tsri = 6
# cp = run_CCBlade(input_filename, chordi, twisti, tsri)
# print(cp)
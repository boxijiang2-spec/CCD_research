import pandas as pd
import numpy as np
from airfoilprep import Polar, Airfoil
import os

def read_polar_data(filepath):
    """Reads polar data from an XFOIL-generated text file."""
    with open(filepath, 'r') as file:
        lines = file.readlines()

    # Find the start of the data table
    start = False
    data = []
    for line in lines:
        if start and line.strip():
            parts = line.split()
            try:
                alpha = float(parts[0])
                cl = float(parts[1])
                cd = float(parts[2])
                cm = float(parts[4])
                data.append((alpha, cl, cd, cm))
            except ValueError:
                continue  # Handles cases where conversion fails
        elif 'alpha' in line.lower() and 'cl' in line.lower() and 'cd' in line.lower() and 'cm' in line.lower():
            start = True  # Data starts after the headers are found

    return data

def extend_data(filepath, output_filename, Re = 8e5, cdmax = 1.3, cdmin =0.01):

    polar_data = read_polar_data(filepath)
    polar_df = pd.DataFrame(polar_data, columns=['Alpha', 'Cl', 'Cd', 'Cm'])
    polar = Polar(Re, polar_df['Alpha'], polar_df['Cl'], polar_df['Cd'], polar_df['Cm'])
    af = Airfoil([polar])
    alpha = np.arange(-180, 180)
    # compute a 3D corrected and extended airfoil
    af_extrap1 = af.extrapolate(cdmax=cdmax, cdmin=cdmin)
    # alpha, Re, cl, cd, cm = af_extrap1.createDataGrid()
    af_extrap1.writeToAerodynFile(output_filename)

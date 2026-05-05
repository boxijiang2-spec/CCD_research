import pandas as pd
import numpy as np
from airfoilprep import Polar, Airfoil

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



# Example usage: path to your polar data file
polar_data_path = './polar_data/NACA_26_403_127_polar.txt'
polar_data = read_polar_data(polar_data_path)

# Create a DataFrame from your polar data
polar_df = pd.DataFrame(polar_data, columns=['Alpha', 'Cl', 'Cd','Cm'])

Re = 8e5
# # Convert DataFrame to Polar object
polar = Polar(Re, polar_df['Alpha'], polar_df['Cl'], polar_df['Cd'], polar_df['Cm'])
af = Airfoil([polar])
#
cdmax = 1.3
cdmin = 0.01
alpha = np.arange(-180, 180)
# compute a 3D corrected and extended airfoil
af_extrap1 = af.extrapolate(cdmax=cdmax, cdmin=cdmin)
alpha, Re, cl, cd, cm = af_extrap1 .createDataGrid()

af_extrap1.writeToAerodynFile('nacatestexp.dat')


# # If you need to visualize the extrapolated data
#
# plt.figure()
# plt.plot(alpha, cl, label='Lift Coefficient (Cl)')
# plt.plot(alpha, cd, label='Drag Coefficient (Cd)')
# plt.xlabel('Angle of Attack (degrees)')
# plt.ylabel('Coefficient')
# plt.title('Extrapolated Polar Data')
# plt.legend()
# plt.grid(True)
# plt.show()


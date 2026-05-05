import numpy as np
import os
import pyDOE2 as doe
import matplotlib.pyplot as plt
from Define_Samples import scale_samples
from NACA_generator import generate_naca_airfoil, save_airfoil
from Run_polar_rev import run_xfoil
from Define_file_name import format_filename
from Run_polar_extend import extend_data
from Test_run_CCBlade import run_CCBlade
import subprocess

# Example usage:
data_directory = "./data"
plot_directory = "./plot"

# Define the range for each parameter
chord_range = (0.6, 1.4)  # in meters
twist_range = (-10, 10)   # in degrees
thickness_range = (5, 35)  # as percentage of the chord
camber_range = (0, 10)     # as chamber thickness
camber_position = (15, 60) # as chamber position
tsr_range = (2, 10)

# Number of samples
n_samples = 1000

# Generate Latin Hypercube Samples
samples = doe.lhs(6, samples=n_samples, criterion='center')  # 4 for chord, twist, thickness, camber
chord_samples = scale_samples(samples[:, 0], *chord_range)
twist_samples = scale_samples(samples[:, 1], *twist_range)
thickness_samples = scale_samples(samples[:, 2], *thickness_range)
camber_samples = scale_samples(samples[:, 3], *camber_range)
camber_position_samples = scale_samples(samples[:, 4], *camber_position)
tsr_samples = scale_samples(samples[:, 5], *tsr_range)

n = n_samples

# for i in range(n):
#     camber_pct = camber_samples[i]
#     camber_pos_pct = camber_position_samples[i]
#     thickness_pct = thickness_samples[i]
#     x, y = generate_naca_airfoil(camber_pct, camber_pos_pct, thickness_pct)
#     filename = format_filename(camber_pct, camber_pos_pct, thickness_pct, '.dat')
#     figurename = format_filename(camber_pct, camber_pos_pct, thickness_pct, '.png')
#     save_airfoil(os.path.join(data_directory, filename), x, y)
#     plt.figure(figsize=(10, 5))
#     plt.plot(x, y)
#     plt.savefig(os.path.join(plot_directory, figurename))

# Define
output_dir = './polar_data/'
os.makedirs(output_dir, exist_ok=True)

for i in range(n):
    airfoil_file = format_filename(camber_samples[i], camber_position_samples[i], thickness_samples[i], '.dat')
    airfoil_path = os.path.join(data_directory, airfoil_file)
    output_filename = os.path.join(output_dir, f'{airfoil_file[:-4]}_polar.txt')
    run_xfoil(airfoil_path, output_filename)

# Output directory
input_dir = './polar_data/'
output_dir = './polar_data_extended/'
os.makedirs(output_dir, exist_ok=True)

for i in range(n):
    airfoil_file = format_filename(camber_samples[i], camber_position_samples[i], thickness_samples[i], '.dat')
    input_filename = os.path.join(input_dir, f'{airfoil_file[:-4]}_polar.txt')
    output_filename = os.path.join(output_dir, f'{airfoil_file[:-4]}_ext.dat')
    extend_data(input_filename, output_filename)

# Calculate using CCblade
input_dir = './polar_data_extended/'
cprange = (0,0)
cp_samples = scale_samples(samples[:, 0], *cprange)

for i in range(n):
    airfoil_file = format_filename(camber_samples[i], camber_position_samples[i], thickness_samples[i], '.dat')
    input_filename = os.path.join(input_dir, f'{airfoil_file[:-4]}_ext.dat')
    chordi = chord_samples[i]
    twisti = twist_samples[i]
    tsri = tsr_samples[i]
    cp_samples[i] = run_CCBlade(input_filename, chordi, twisti, tsri)


data_finalout = np.column_stack((chord_samples, twist_samples, thickness_samples, camber_samples, camber_position_samples, tsr_samples, cp_samples))

# Define the file path for output
output_filepath = './sampled_dataFeb25_1500.csv'
# Save data to CSV
np.savetxt(output_filepath, data_finalout, delimiter=',', header='Chord,Twist,Thickness,Camber,Camberp,tsr,cp', comments='', fmt='%0.4f')

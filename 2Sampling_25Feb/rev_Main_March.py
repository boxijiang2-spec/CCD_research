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

# Number of samples
n_samples = 600

# Define directories
data_directory = "./data"
plot_directory = "./plot"
polar_data_dir = "./polar_data/"
polar_extended_dir = "./polar_data_extended/"
output_filepath = "./sampled_dataJune25_600.csv"
failure_log_filepath = "./failed_cases_summary.txt"

# Ensure directories exist
os.makedirs(data_directory, exist_ok=True)
os.makedirs(plot_directory, exist_ok=True)
os.makedirs(polar_data_dir, exist_ok=True)
os.makedirs(polar_extended_dir, exist_ok=True)

# Define parameter ranges
chord_range = (0.7, 1.3)  # Chord length (m)
twist_range = (-6, 6)  # Twist angle (degrees)
thickness_range = (9, 26)  # Thickness (% of chord)
camber_range = (2.5, 8.5)  # Camber thickness
camber_position = (14, 46)  # Camber position (% of chord)
tsr_range = (3, 9)  # Tip-Speed Ratio (TSR)
cprange = (0, 0)  # Placeholder for CP



# Generate Latin Hypercube Samples
samples = doe.lhs(6, samples=n_samples, criterion='center')
chord_samples = scale_samples(samples[:, 0], *chord_range)
twist_samples = scale_samples(samples[:, 1], *twist_range)
thickness_samples = scale_samples(samples[:, 2], *thickness_range)
camber_samples = scale_samples(samples[:, 3], *camber_range)
camber_position_samples = scale_samples(samples[:, 4], *camber_position)
tsr_samples = scale_samples(samples[:, 5], *tsr_range)
cp_samples = np.full(n_samples, np.nan)  # Initialize cp_samples with NaN

failed_cases = []  # To track failed airfoils

### **Step 1: Generate Airfoils**
for i in range(n_samples):
    try:
        camber_pct = camber_samples[i]
        camber_pos_pct = camber_position_samples[i]
        thickness_pct = thickness_samples[i]

        x, y = generate_naca_airfoil(camber_pct, camber_pos_pct, thickness_pct)
        filename = format_filename(camber_pct, camber_pos_pct, thickness_pct, ".dat")
        figurename = format_filename(camber_pct, camber_pos_pct, thickness_pct, ".png")

        save_airfoil(os.path.join(data_directory, filename), x, y)
        # Uncomment to save plots
        # plt.figure(figsize=(10, 5))
        # plt.plot(x, y)
        # plt.savefig(os.path.join(plot_directory, figurename))

    except Exception as e:
        print(f"[ERROR] Airfoil generation failed for sample {i}: {e}")
        failed_cases.append((i, "Airfoil Generation"))
        continue  # Skip this sample

### **Step 2: Run XFOIL to Generate Polar Data**
for i in range(n_samples):
    try:
        airfoil_file = format_filename(camber_samples[i], camber_position_samples[i], thickness_samples[i], ".dat")
        airfoil_path = os.path.join(data_directory, airfoil_file)
        output_filename = os.path.join(polar_data_dir, f"{airfoil_file[:-4]}_polar.txt")

        run_xfoil(airfoil_path, output_filename)

    except Exception as e:
        print(f"[ERROR] XFOIL failed for {airfoil_path}: {e}")
        failed_cases.append((i, "XFOIL"))
        continue  # Skip this sample

### **Step 3: Extend Polar Data**
for i in range(n_samples):
    try:
        airfoil_file = format_filename(camber_samples[i], camber_position_samples[i], thickness_samples[i], ".dat")
        input_filename = os.path.join(polar_data_dir, f"{airfoil_file[:-4]}_polar.txt")
        output_filename = os.path.join(polar_extended_dir, f"{airfoil_file[:-4]}_ext.dat")

        extend_data(input_filename, output_filename)

    except Exception as e:
        print(f"[ERROR] Polar extension failed for {input_filename}: {e}")
        failed_cases.append((i, "Polar Extension"))
        continue  # Skip this sample

### **Step 4: Compute Performance Using CCBlade**
for i in range(n_samples):
    try:
        airfoil_file = format_filename(camber_samples[i], camber_position_samples[i], thickness_samples[i], ".dat")
        input_filename = os.path.join(polar_extended_dir, f"{airfoil_file[:-4]}_ext.dat")

        chordi = chord_samples[i]
        twisti = twist_samples[i]
        tsri = tsr_samples[i]

        cp_samples[i] = run_CCBlade(input_filename, chordi, twisti, tsri)

    except Exception as e:
        print(f"[ERROR] CCBlade computation failed for {input_filename}: {e}")
        failed_cases.append((i, "CCBlade"))
        continue  # Skip this sample

### **Step 5: Save Final Data**
# Stack data and remove any failed cases
valid_indices = np.isfinite(cp_samples)  # Only keep valid data
data_finalout = np.column_stack((
    chord_samples[valid_indices],
    twist_samples[valid_indices],
    thickness_samples[valid_indices],
    camber_samples[valid_indices],
    camber_position_samples[valid_indices],
    tsr_samples[valid_indices],
    cp_samples[valid_indices]
))

# Save valid data to CSV
np.savetxt(output_filepath, data_finalout, delimiter=',',
           header='Chord,Twist,Thickness,Camber,Camberp,TSR,CP', comments='', fmt='%0.4f')

### **Step 6: Save Failure Log to a File**
with open(failure_log_filepath, "w") as f:
    if failed_cases:
        f.write("=== Summary of Failures ===\n")
        for case in failed_cases:
            f.write(case + "\n")
    else:
        f.write("No failures occurred. All samples were processed successfully.\n")

### **Summary of Failures in Console**
print("\n=== Summary of Failures ===")
if failed_cases:
    for case in failed_cases:
        print(case)
else:
    print("No failures occurred. All samples were processed successfully.")

print(f"\nFinal valid dataset saved to {output_filepath}")
print(f"Failure summary saved to {failure_log_filepath}")

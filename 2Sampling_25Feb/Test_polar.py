import os
import subprocess

# Define the path to your XFOIL executable
xfoil_path = 'xfoil.exe'

# List of airfoil data files
airfoil_files = ['NACA_17_436_212.dat']

# Output directory
output_dir = './polar_data/'
os.makedirs(output_dir, exist_ok=True)

# Loop through each airfoil file
for airfoil in airfoil_files:
    output_filename = os.path.join(output_dir, f'{airfoil[:-4]}_polar.txt')
    # Start XFOIL process
    proc = subprocess.Popen(xfoil_path, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    # Define XFOIL commands
    commands = f"""
    LOAD {airfoil}
    pane
    ppar
    n
    200


    oper
    visc
    8e5
    vpar
    n
    4

    ITER
    1000
    pacc
    {output_filename} 
        
    aseq -2 15 0.5
    pacc
        
        """

    # Communicate with XFOIL
    stdout, stderr = proc.communicate(commands.encode())
    print(stdout.decode())

    # Check for errors
    if stderr:
        print(stderr.decode())

    proc.terminate()

print("Processing complete!")

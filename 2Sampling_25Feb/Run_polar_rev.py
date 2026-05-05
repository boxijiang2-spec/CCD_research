import subprocess


def run_xfoil(airfoil_path, output_filename, re=500000, mach=0, alpha_start=0, alpha_end=12, alpha_step=0.5):
    """
    This function runs XFOIL and extracts the polar data for a specified airfoil.
    """

    # Prepare the commands to send to XFOIL
    input_commands = f"""
    LOAD {airfoil_path}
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
    
    quit
        
        """

    # Start XFOIL process
    process = subprocess.run(['xfoil'], input=input_commands, text=True, capture_output=True)
    if process.returncode != 0:
        print(f"Error running XFOIL: {process.stderr}")
    else:
        print(f"XFOIL run completed: {airfoil_path}")



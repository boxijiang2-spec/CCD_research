import subprocess


def run_xfoil(airfoil_path, re=500000, mach=0, alpha_start=0, alpha_end=12, alpha_step=0.5):
    """
    This function runs XFOIL and extracts the polar data for a specified airfoil.
    """
    # Prepare the commands to send to XFOIL
    input_commands = f"""
    LOAD {airfoil_path}
    OPER
    VISC {re}
    MACH {mach}
    PACC
    {airfoil_path.replace('.dat', '_polar.dat')}  # Output file for polar data
    {airfoil_path.replace('.dat', '_polar.log')}  # Log file
    ASEQ {alpha_start} {alpha_end} {alpha_step}
    PQUIT
    """

    # Start XFOIL process
    process = subprocess.run(['xfoil'], input=input_commands, text=True, capture_output=True)
    if process.returncode != 0:
        print(f"Error running XFOIL: {process.stderr}")
    else:
        print(f"XFOIL run completed: {airfoil_path}")



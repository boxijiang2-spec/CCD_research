def format_filename(camber_pct, camber_pos_pct, thickness_pct, extension):
    """Formats filenames using scaled integer values."""
    # Scale the parameters by 10 and convert to integers
    camber_int = int(camber_pct * 10)
    camber_pos_int = int(camber_pos_pct * 10)
    thickness_int = int(thickness_pct * 10)

    # Combine parts into the final filename with the proper extension
    filename = f"NACA_{camber_int}_{camber_pos_int}_{thickness_int}{extension}"
    return filename
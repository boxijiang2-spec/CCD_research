import numpy as np
import pyDOE2 as doe

# Define the range for each parameter
chord_range = (0.5, 2.0)  # in meters
twist_range = (-10, 30)   # in degrees
thickness_range = (10, 20)  # as percentage of the chord
camber_range = (0, 6)     # as percentage of the chord

# Number of samples
n_samples = 200

# Generate Latin Hypercube Samples
samples = doe.lhs(4, samples=n_samples, criterion='center')  # 4 for chord, twist, thickness, camber

# Scale samples to the respective ranges
def scale_samples(samples, range_min, range_max):
    return samples * (range_max - range_min) + range_min

chord_samples = scale_samples(samples[:, 0], *chord_range)
twist_samples = scale_samples(samples[:, 1], *twist_range)
thickness_samples = scale_samples(samples[:, 2], *thickness_range)
camber_samples = scale_samples(samples[:, 3], *camber_range)

# Combine into a structured array (if needed for your application)
data = np.column_stack((chord_samples, twist_samples, thickness_samples, camber_samples))

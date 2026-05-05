import pickle
import numpy as np

# Load the model from the pickle file
model_filename = 'turbinekrigingFeb25rev4.pkl.pkl'
with open(model_filename, 'rb') as file:
    loaded_model = pickle.load(file)

import numpy as np
import matplotlib.pyplot as plt

# Define the fixed turbine parameters (example values)
# fixed_chord = 1  # in meters
# fixed_twist = 0    # in degrees
# fixed_thickness = 15  # as percentage of the chord
# fixed_camber = 6  # as percentage of the chord
# fixed_camberp = 38  # as percentage of the chord

# Step 2: Define baseline parameters
twist = 0  # in degrees
thickness = 15.0  # as percentage of the chord
camber = 6.0  # as percentage of the chord
camber_position = 38.0  # as percentage of the chord
TSR = 6.0  # specific Tip Speed Ratio

# Step 3: Define the range of chord lengths to evaluate
chord_lengths = np.linspace(0.7, 1.3, num=10)  # From 1.0 to 2.0 meters, 10 points

# Prepare to collect results
cps = []

# Step 4: Evaluate the model for each chord length
for chord in chord_lengths:
    # Prepare the input array for the surrogate model
    xt = np.array([[chord, twist, thickness, camber, camber_position, TSR]])

    # Predict Cp using the surrogate model
    cp_predicted = loaded_model.predict_values(xt)
    cps.append(cp_predicted.squeeze())

# Step 5: Display or plot the results
plt.figure(figsize=(10, 5))
plt.plot(chord_lengths, cps, marker='o', linestyle='-', color='blue')
plt.xlabel('Chord Length (scale by 1)')
plt.ylabel('Predicted Power Coefficient (Cp)')
plt.title('Effect of Chord Length on Cp')
plt.grid(True)
plt.show()

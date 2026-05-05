import pickle

# Load the model from the pickle file
model_filename = 'turbinekrigingFeb25rev4.pkl'
with open(model_filename, 'rb') as file:
    loaded_model = pickle.load(file)

import numpy as np
import matplotlib.pyplot as plt

fixed_chord = 1.0  # in meters
fixed_twist = -0.63    # in degrees
fixed_thickness = 11.8  # as percentage of the chord
fixed_camber = 6.57  # as percentage of the chord
fixed_camberp = 36  # as percentage of the chord
tsr_values = np.linspace(3, 9, 20)  # From TSR=4 to TSR=12, 20 points
test_cases = np.tile(np.array([fixed_chord, fixed_twist, fixed_thickness, fixed_camber, fixed_camberp]), (len(tsr_values), 1))
test_cases = np.column_stack((test_cases, tsr_values))  # Append the TSR values
predicted_cp = np.array([loaded_model.predict_values(case.reshape(1, -1)) for case in test_cases])# Reshape the predicted_cp array to remove unnecessary dimensions
predicted_cp = predicted_cp.squeeze()  # This should change the shape from (20, 1, 1) to (20,)

# fixed_chord2 = 1.12  # in meters
# fixed_twist2 = -4.37    # in degrees
# fixed_thickness2 = 18.29  # as percentage of the chord
# fixed_camber2 = 5.39  # as percentage of the chord
# fixed_camberp2= 39.9  # as percentage of the chord
# tsr_values = np.linspace(3, 9, 20)  # From TSR=4 to TSR=12, 20 points
# test_cases2 = np.tile(np.array([fixed_chord2, fixed_twist2, fixed_thickness2, fixed_camber2, fixed_camberp2]), (len(tsr_values), 1))
# test_cases2 = np.column_stack((test_cases2, tsr_values))  # Append the TSR values
# predicted_cp2 = np.array([loaded_model.predict_values(case.reshape(1, -1)) for case in test_cases2])# Reshape the predicted_cp array to remove unnecessary dimensions
# predicted_cp2 = predicted_cp2.squeeze()  # This should change the shape from (20, 1, 1) to (20,)
fixed_chord2 = 0.8  # in meters
fixed_twist2 = -0.17    # in degrees
fixed_thickness2 = 20.89  # as percentage of the chord
fixed_camber2 = 6.54  # as percentage of the chord
fixed_camberp2= 36.8  # as percentage of the chord
tsr_values = np.linspace(3, 9, 20)  # From TSR=4 to TSR=12, 20 points
test_cases2 = np.tile(np.array([fixed_chord2, fixed_twist2, fixed_thickness2, fixed_camber2, fixed_camberp2]), (len(tsr_values), 1))
test_cases2 = np.column_stack((test_cases2, tsr_values))  # Append the TSR values
predicted_cp2 = np.array([loaded_model.predict_values(case.reshape(1, -1)) for case in test_cases2])# Reshape the predicted_cp array to remove unnecessary dimensions
predicted_cp2 = predicted_cp2.squeeze()  # This should change the shape from (20, 1, 1) to (20,)


# fixed_chord2 = 1.0  # in meters
# fixed_twist2 = -2.30    # in degrees
# fixed_thickness2 = 18.27  # as percentage of the chord
# fixed_camber2 = 3.65  # as percentage of the chord
# fixed_camberp2= 31  # as percentage of the chord
# tsr_values = np.linspace(3, 9, 20)  # From TSR=4 to TSR=12, 20 points
# test_cases2 = np.tile(np.array([fixed_chord2, fixed_twist2, fixed_thickness2, fixed_camber2, fixed_camberp2]), (len(tsr_values), 1))
# test_cases2 = np.column_stack((test_cases2, tsr_values))  # Append the TSR values
# predicted_cp2 = np.array([loaded_model.predict_values(case.reshape(1, -1)) for case in test_cases2])# Reshape the predicted_cp array to remove unnecessary dimensions
# predicted_cp2 = predicted_cp2.squeeze()  # This should change the shape from (20, 1, 1) to (20,)


# IEEE-style figure
plt.figure(figsize=(3.5, 2.5))  # Size suitable for one-column IEEE format
plt.plot(tsr_values, predicted_cp2, marker='d', linestyle='-', color='lightblue', label='RCCD', markersize=3)
plt.plot(tsr_values, predicted_cp, marker='o', linestyle='--', color='lightgreen', label='Sequential', markersize=3)

plt.grid(True, linestyle=':', linewidth=0.5)
plt.xticks(fontsize=9)
plt.yticks(fontsize=9)
plt.legend(fontsize=9, loc='best', frameon=False)
plt.xlabel('Tip Speed Ratio $\lambda$', fontsize=10)
plt.ylabel('Power Coefficient $C_P$', fontsize=10)

# Tight layout and save
plt.tight_layout()
plt.savefig('C_P.png', dpi = 600)  # Use PDF or EPS for IEEE
plt.show()


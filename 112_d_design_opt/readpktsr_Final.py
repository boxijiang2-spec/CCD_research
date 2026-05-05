import pickle

# Load the model from the pickle file
model_filename = 'turbinekrigingFeb25rev6.pkl'
with open(model_filename, 'rb') as file:
    loaded_model = pickle.load(file)

import numpy as np
import matplotlib.pyplot as plt

fixed_chord = 0.8  # in meters
fixed_twist = -3.72    # in degrees
fixed_thickness = 14.76  # as percentage of the chord
fixed_camber = 4.84  # as percentage of the chord
fixed_camberp = 30.5  # as percentage of the chord
tsr_values = np.linspace(3, 8, 20)  # From TSR=4 to TSR=12, 20 points
test_cases = np.tile(np.array([fixed_chord, fixed_twist, fixed_thickness, fixed_camber, fixed_camberp]), (len(tsr_values), 1))
test_cases = np.column_stack((test_cases, tsr_values))  # Append the TSR values
predicted_cp = np.array([loaded_model.predict_values(case.reshape(1, -1)) for case in test_cases])# Reshape the predicted_cp array to remove unnecessary dimensions
predicted_cp = predicted_cp.squeeze()  # This should change the shape from (20, 1, 1) to (20,)

fixed_chord2 = 1.2  # in meters
fixed_twist2 = -1.13   # in degrees
fixed_thickness2 = 18.72  # as percentage of the chord
fixed_camber2 = 4.67 # as percentage of the chord
fixed_camberp2= 40  # as percentage of the chord
tsr_values = np.linspace(3, 8, 20)  # From TSR=4 to TSR=12, 20 points
test_cases2 = np.tile(np.array([fixed_chord2, fixed_twist2, fixed_thickness2, fixed_camber2, fixed_camberp2]), (len(tsr_values), 1))
test_cases2 = np.column_stack((test_cases2, tsr_values))  # Append the TSR values
predicted_cp2 = np.array([loaded_model.predict_values(case.reshape(1, -1)) for case in test_cases2])# Reshape the predicted_cp array to remove unnecessary dimensions
predicted_cp2 = predicted_cp2.squeeze()  # This should change the shape from (20, 1, 1) to (20,)

# fixed_chord2 = 0.89  # in meters
# fixed_twist2 = -2.42    # in degrees
# fixed_thickness2 = 13.44  # as percentage of the chord
# fixed_camber2 = 4.117  # as percentage of the chord
# fixed_camberp2= 34.71  # as percentage of the chord
# tsr_values = np.linspace(3, 9, 20)  # From TSR=4 to TSR=12, 20 points
# test_cases2 = np.tile(np.array([fixed_chord2, fixed_twist2, fixed_thickness2, fixed_camber2, fixed_camberp2]), (len(tsr_values), 1))
# test_cases2 = np.column_stack((test_cases2, tsr_values))  # Append the TSR values
# predicted_cp2 = np.array([loaded_model.predict_values(case.reshape(1, -1)) for case in test_cases2])# Reshape the predicted_cp array to remove unnecessary dimensions
# predicted_cp2 = predicted_cp2.squeeze()  # This should change the shape from (20, 1, 1) to (20,)

# fixed_chord2 = 0.82  # in meters
# fixed_twist2 = -2.30    # in degrees
# fixed_thickness2 = 13.27  # as percentage of the chord
# fixed_camber2 = 3.65  # as percentage of the chord
# fixed_camberp2= 31  # as percentage of the chord
# tsr_values = np.linspace(3, 9, 20)  # From TSR=4 to TSR=12, 20 points
# test_cases2 = np.tile(np.array([fixed_chord2, fixed_twist2, fixed_thickness2, fixed_camber2, fixed_camberp2]), (len(tsr_values), 1))
# test_cases2 = np.column_stack((test_cases2, tsr_values))  # Append the TSR values
# predicted_cp2 = np.array([loaded_model.predict_values(case.reshape(1, -1)) for case in test_cases2])# Reshape the predicted_cp array to remove unnecessary dimensions
# predicted_cp2 = predicted_cp2.squeeze()  # This should change the shape from (20, 1, 1) to (20,)

tsrstar =np.argmax(predicted_cp2)
cpmax = np.max(predicted_cp2)
print(cpmax)
print(tsr_values[tsrstar])





# IEEE-style figure
plt.figure(figsize=(4, 2.5))  # Size suitable for one-column IEEE format
plt.plot(tsr_values, predicted_cp2, marker='d', linestyle='-', color='tab:blue', label='RCCD', markersize=3)
plt.plot(tsr_values, predicted_cp, marker='o', linestyle='--', color='tab:green', label='Sequential', markersize=3)

plt.grid(True, linestyle=':', linewidth=0.5)
plt.xticks(fontsize=9)
plt.yticks(fontsize=9)
plt.legend(fontsize=9, loc='best', frameon=False)
plt.xlabel('Tip Speed Ratio $\lambda$', fontsize=9)
plt.ylabel('Power Coefficient $C_P$', fontsize=9)

# Tight layout and save
plt.tight_layout()
plt.savefig('C_P.png', dpi=600,bbox_inches='tight')  # Use PDF or EPS for IEEE
plt.show()


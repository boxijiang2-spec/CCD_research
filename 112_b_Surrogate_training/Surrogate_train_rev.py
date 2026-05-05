import numpy as np
import matplotlib.pyplot as plt
import pyDOE2 as doe
import pickle
from smt.surrogate_models import KRG, KPLS
import xlsxwriter

output_filepath = './sampled_dataJune25_600.csv'
loaded_data = np.loadtxt(output_filepath, delimiter=',', skiprows=1)

# np.savetxt(output_filepath, data_finalout, delimiter=',', header='Chord,Twist,Thickness,Camber,Camberp,tsr,cp', comments='', fmt='%0.4f')
chord = loaded_data[:, 0]
twist = loaded_data[:, 1]
thickness = loaded_data[:, 2]
camber = loaded_data[:, 3]
camberp = loaded_data[:, 4]
tsr = loaded_data[:, 5]
cp = loaded_data[:, 6]

num = len(cp)
xt = np.ones((num, 6))
xt[:, 0] = np.array(chord)
xt[:, 1] = np.array(twist)
xt[:, 2] = np.array(thickness)
xt[:, 3] = np.array(camber)
xt[:, 4] = np.array(camberp)
xt[:, 5] = np.array(tsr)
yt = np.array(cp)

sm = KRG(theta0=[1e-2],
            corr="squar_exp",
            theta_bounds = [1e-2, 2.0],
            nugget=1e-8,
            print_global=False)

sm.set_training_values(xt, yt)
sm.train()

# Define the fixed turbine parameters (example values)
fixed_chord = 1  # in meters
fixed_twist = 0    # in degrees
fixed_thickness = 21  # as percentage of the chord
fixed_camber = 6  # as percentage of the chord
fixed_camberp = 36  # as percentage of the chord

# Define the range of TSRs to test
tsr_values = np.linspace(3, 9, 20)  # From TSR=4 to TSR=12, 20 points

# Generate test cases
test_cases = np.tile(np.array([fixed_chord, fixed_twist, fixed_thickness, fixed_camber, fixed_camberp]), (len(tsr_values), 1))
test_cases = np.column_stack((test_cases, tsr_values))  # Append the TSR values

# Predict Cp using the surrogate model for each test case
predicted_cp = np.array([sm.predict_values(case.reshape(1, -1)) for case in test_cases])# Reshape the predicted_cp array to remove unnecessary dimensions
predicted_cp = predicted_cp.squeeze()  # This should change the shape from (20, 1, 1) to (20,)

print(predicted_cp)
cp= np.array([0.25078695, 0.30602099, 0.35565047, 0.39678026, 0.42820586, 0.45023534, 0.46416799, 0.47221691, 0.4760916,  0.47646803, 0.47368515, 0.46796713, 0.4595866,  0.44880068, 0.43580828, 0.42075474, 0.40384706, 0.38518613, 0.36473052, 0.34241079])

plt.figure(figsize=(10, 6))
plt.plot(tsr_values, predicted_cp, marker='o', linestyle='-', color='blue', label='predict')
plt.plot(tsr_values, cp, marker='*', linestyle='-', color='red', label='actual')
plt.legend()
plt.xlabel('Tip Speed Ratio (TSR)')
plt.ylabel('Predicted Power Coefficient (Cp)')
plt.title('Predicted Turbine Performance across Different TSRs')
plt.grid(True)
plt.show()


# Write to pickle
filename = "turbinekrigingFeb25rev6.pkl"
with open(filename, "wb") as f:
   pickle.dump(sm, f)
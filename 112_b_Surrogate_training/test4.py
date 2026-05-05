import numpy as np
import matplotlib.pyplot as plt
from smt.surrogate_models import KRG
from sklearn.metrics import mean_squared_error

output_filepath = './sampled_data3.csv'
loaded_data = np.loadtxt(output_filepath, delimiter=',', skiprows=1)

# Variables
chord = loaded_data[:, 0]
twist = loaded_data[:, 1]
thickness = loaded_data[:, 2]
camber = loaded_data[:, 3]
camberp = loaded_data[:, 4]
tsr = loaded_data[:, 5]
cp = loaded_data[:, 6]

# Prepare the design matrix xt and response yt
num = len(cp)
xt = np.column_stack((chord, twist, thickness, camber, camberp, tsr))
yt = np.array(cp)

# Initialize arrays for plotting
predicted_cp = np.empty_like(yt)
actual_cp = np.empty_like(yt)

# LOO cross-validation
for i in range(num):
    # Create train and test sets
    xt_train = np.delete(xt, i, axis=0)
    yt_train = np.delete(yt, i, axis=0)
    xt_test = xt[i, :].reshape(1, -1)
    yt_test = yt[i]

    # Surrogate model training
    sm = KRG(theta0=[1e-2],
             corr="squar_exp",
             theta_bounds=[1e-2, 2.0],
             nugget=1e-8,
             print_global=False)
    sm.set_training_values(xt_train, yt_train)
    sm.train()

    # Prediction
    yt_pred = sm.predict_values(xt_test)

    # Store predictions for plotting
    predicted_cp[i] = yt_pred
    actual_cp[i] = yt_test

# Plotting
plt.figure(figsize=(10, 6))
plt.scatter(actual_cp, predicted_cp, color='blue', label='Predicted vs. Actual')
plt.plot([actual_cp.min(), actual_cp.max()], [actual_cp.min(), actual_cp.max()], 'r--', lw=2, label='Ideal Fit')
plt.xlabel('Actual Cp')
plt.ylabel('Predicted Cp')
plt.title('LOO Cross-Validation Results')
plt.legend()
plt.grid(True)
plt.show()

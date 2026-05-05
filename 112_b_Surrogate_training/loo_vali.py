import numpy as np
import matplotlib.pyplot as plt
from smt.surrogate_models import KRG
from sklearn.metrics import mean_squared_error

# Load your data
output_filepath = './sampled_dataFeb25_150.csv'
loaded_data = np.loadtxt(output_filepath, delimiter=',', skiprows=1)
X = loaded_data[:, :6]  # input features
y = loaded_data[:, 6]   # target Cp

# Leave-One-Out Prediction
n = len(y)
y_pred = np.zeros(n)

for i in range(n):
    X_train = np.delete(X, i, axis=0)
    y_train = np.delete(y, i, axis=0)
    X_test = X[i].reshape(1, -1)

    model = KRG(theta0=[1e-2], corr="squar_exp", theta_bounds=[1e-2, 2.0], nugget=1e-8)
    model.set_training_values(X_train, y_train)
    model.train()

    y_pred[i] = model.predict_values(X_test)

# Calculate RMSE
rmse = np.sqrt(mean_squared_error(y, y_pred))
print(f"LOO RMSE: {rmse:.5f}")

# Plot IEEE-style scatter
plt.figure(figsize=(6, 4))
plt.plot(y, y_pred, 'o', markersize=4, label='Prediction')
plt.plot([min(y), max(y)], [min(y), max(y)], 'k--', label='Ideal')
plt.xlabel('Actual $C_P$', fontsize=12)
plt.ylabel('Predicted $C_P$', fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.grid(True, linestyle='--', linewidth=0.5)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig("leave_one_out_cp_prediction.png", dpi=600, bbox_inches='tight')
plt.show()

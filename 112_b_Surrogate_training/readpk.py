import pickle
import numpy as np

# Load the model from the pickle file
model_filename = 'turbinekrigingFeb25rev2.pkl'
with open(model_filename, 'rb') as file:
    loaded_model = pickle.load(file)

# Now, loaded_model can be used just like the original model
# Define an example input for prediction (ensure it matches the training data format)
single_case = np.array([[1.2, -5, 13.27, 1, 25.03, 5.25]])  # Example input

# Predict using the loaded model
predicted_cp = loaded_model.predict_values(single_case)
print("Predicted Cp using the loaded model:", predicted_cp.squeeze())

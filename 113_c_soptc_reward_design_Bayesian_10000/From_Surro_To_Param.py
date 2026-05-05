import pickle
import numpy as np
import matplotlib.pyplot as plt
from Def_Fig_Style import set_figure_style


def Design_to_param(design=[0.8,  0.9, 10,  2, 40]):
    # Load the model from the pickle file
    model_filename = 'turbinekrigingFeb25rev6.pkl'
    with open(model_filename, 'rb') as file:
        loaded_model = pickle.load(file)
    fixed_chord = design[0]
    fixed_twist = design[1]
    fixed_thickness = design[2]
    fixed_camber = design[3]
    fixed_camberp = design[4]
    tsr_values = np.linspace(3, 10, 70)  # From TSR=2 to 10
    # Generate test cases
    test_cases = np.tile(np.array([fixed_chord, fixed_twist, fixed_thickness, fixed_camber, fixed_camberp]),
                         (len(tsr_values), 1))
    test_cases = np.column_stack((test_cases, tsr_values))  # Append the TSR values

    # Predict Cp using the surrogate model for each test case
    predicted_cp = np.array([loaded_model.predict_values(case.reshape(1, -1)) for case in
                             test_cases])  # Reshape the predicted_cp array to remove unnecessary dimensions
    predicted_cp = predicted_cp.squeeze()  # This should change the shape from (20, 1, 1) to (20,)
    predicted_cq = predicted_cp/tsr_values
    c = np.polyfit(tsr_values, predicted_cq, 4)
    # c is the polynomial prediction results for cq
    return predicted_cp,c


if __name__ == "__main__":
    design = [1,  0, 15,  3, 25]
    design2 = [0.8, -1.57, 9.48706467, 4.98761132, 34.64698375]  # RCCD
    design3 = [0.8, -1.86, 10.2, 4.7, 35.7]  # RCCD
    predicted_cp, c = Design_to_param(design)
    predicted_cp2, c = Design_to_param(design2)
    predicted_cp3, c = Design_to_param(design3)
    tsr_values = np.linspace(3, 10, 70)  # From TSR=3 to 10
    predicted_cq = np.array(predicted_cp)/tsr_values
    predicted_cq3 = np.array(predicted_cp3) / tsr_values
    c4 = np.polyfit(tsr_values, predicted_cq3, 4)
    print(c4)

    x_fit = np.linspace(min(tsr_values), max(tsr_values), 100)  # More points for a smooth curve
    y_fit = np.polyval(c4, x_fit)

    set_figure_style()
    width = 3.3  # Width in inches
    height = width * 0.75  # Maintain aspect ratio (4:3)
    plt.figure(figsize=(width, height))
    plt.scatter(tsr_values, predicted_cp, marker='o', linestyle='-', color='blue', label='Baseline')
    plt.scatter(tsr_values, predicted_cp2, marker='o', linestyle='--', color='black', label='RCCD')
    plt.scatter(tsr_values, predicted_cp3, marker='*', linestyle='-.', color='red', label='DCCD')
    # plt.plot(x_fit, y_fit, color='black', label='Curve-fitting result')
    plt.gca().spines['top'].set_visible(False)  # Remove bounding box
    plt.gca().spines['right'].set_visible(False)
    plt.legend(frameon=False)
    plt.xlabel('$\lambda$', va='center')
    plt.ylabel('$C_P$', rotation=1, labelpad=5, va='center')
    plt.savefig('Cp1.png', dpi=300)
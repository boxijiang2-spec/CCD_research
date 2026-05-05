import numpy as np
import openmdao.api as om
import pickle

class Computation(om.ExplicitComponent):
    def initialize(self):
        self.options.declare('filename',
                             types=str,
                             default="turbinekriging.pkl")
    def setup(self):


        self.add_input("theta", val=0)
        self.add_input("chord", val=0)
        self.add_input("thickness", val=0)
        self.add_input("camber", val=0)
        self.add_input("camberp", val=0)
        self.add_input("tsr", val=10)
        self.add_output("Cp", val=0)

    def setup_partials(self):
            # Finite difference all partials.
        self.declare_partials("Cp", "*")

    def compute (self, inputs, outputs):
        sm2 = None
        with open(self.options['filename'], "rb") as f:
            sm2 = pickle.load(f)

        single_chord = inputs["chord"].item()
        single_twist = inputs["theta"].item()
        single_thickness = inputs["thickness"].item()
        single_camber = inputs["camber"].item()
        single_camberp = inputs["camberp"].item()
        single_tsr = inputs["tsr"].item()

        # Prepare the input array, ensuring it matches the expected input shape
        single_case = np.array([[single_chord, single_twist, single_thickness,
                                 single_camber, single_camberp, single_tsr]])
        # single_case = np.array([[single_chord, 5, 15, 3, 25, 8]])  # Example input
        print(single_case)
        # Predict Cp using the surrogate model
        outputs["Cp"] = sm2.predict_values(single_case)


        # outputs["Cp"] = sm2.predict_values(np.array(x_data)).T[0]


    def compute_partials(self, inputs, partials):
        sm2 = None
        with open(self.options['filename'], "rb") as f:
            sm2 = pickle.load(f)

        single_chord = inputs["chord"].item()
        print(single_chord)
        single_twist = inputs["theta"].item()
        single_thickness = inputs["thickness"].item()
        single_camber = inputs["camber"].item()
        single_camberp = inputs["camberp"].item()
        single_tsr = inputs["tsr"].item()

        # Prepare the input array, ensuring it matches the expected input shape
        single_case = np.array([[single_chord, single_twist, single_thickness,
                                 single_camber, single_camberp, single_tsr]])

        partials["Cp", "chord"]= sm2.predict_derivatives(single_case, kx=0)  # kx=i for the i-th input
        partials["Cp", "theta"] = sm2.predict_derivatives(single_case, kx=1)  # kx=i for the i-th input
        partials["Cp", "thickness"] = sm2.predict_derivatives(single_case, kx=2)  # kx=i for the i-th input
        partials["Cp", "camber"] = sm2.predict_derivatives(single_case, kx=3)  # kx=i for the i-th input
        partials["Cp", "camberp"] = sm2.predict_derivatives(single_case, kx=4)  # kx=i for the i-th input
        partials["Cp", "tsr"] = sm2.predict_derivatives(single_case, kx=5)  # kx=i for the i-th input







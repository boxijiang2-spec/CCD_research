import numpy as np
import openmdao.api as om
import pickle

# Step 1: Load the surrogate model from a pickle file
with open('turbinekrigingFeb25rev5.pkl', 'rb') as file:
    surrogate_model = pickle.load(file)


# Step 2: Create an OpenMDAO component that uses the surrogate model
class SurrogateComponent(om.ExplicitComponent):
    def setup(self):
        # Inputs
        self.add_input('chord', 1.0)
        self.add_input('twist', 0.0)
        self.add_input('thickness', 21.0)
        self.add_input('camber', 6.0)
        self.add_input('camber_position', 36.0)
        self.add_input('TSR', 6.0)

        # Output
        self.add_output('Cp', 0.0)

        # Declare analytical partials
        self.declare_partials('Cp', ['chord', 'twist', 'thickness', 'camber', 'camber_position', 'TSR'])

    def compute(self, inputs, outputs):
        # Prepare input array for surrogate model
        xt = np.array([[inputs['chord'].item(), inputs['twist'].item(), inputs['thickness'].item(),
                        inputs['camber'].item(), inputs['camber_position'].item(), inputs['TSR'].item()]])

        # Predict Cp
        value = surrogate_model.predict_values(xt)

        # Predict gradient of Cp w.r.t. each input variable
        # SMT returns shape (1,1) for each derivative → you need to call once per variable
        gradient = []
        for i in range(6):  # 6 input variables
            deriv = surrogate_model.predict_derivatives(xt, kx=i)
            gradient.append(deriv.item())  # Convert to scalar

        # Save outputs
        outputs['Cp'] = value
        self._dCp_dX = np.array(gradient)

    def compute_partials(self, inputs, partials):
        dCp_dX = self._dCp_dX  # Shape (6,)

        partials['Cp', 'chord'] = dCp_dX[0]
        partials['Cp', 'twist'] = dCp_dX[1]
        partials['Cp', 'thickness'] = dCp_dX[2]
        partials['Cp', 'camber'] = dCp_dX[3]
        partials['Cp', 'camber_position'] = dCp_dX[4]
        partials['Cp', 'TSR'] = dCp_dX[5]


# Step 3: Set up the optimization problem
prob = om.Problem()
model = prob.model

# Add the component to the problem
model.add_subsystem('comp', SurrogateComponent(), promotes=['*'])

# Define the design variables (specify ranges)
model.add_design_var('chord', lower=0.8, upper=1.2, ref=1.0)
model.add_design_var('twist', lower=-4.5, upper=4.5, ref=1.0)
model.add_design_var('thickness', lower=12, upper=26, ref=20.0)
model.add_design_var('camber', lower=3, upper=6.5, ref=5.0)
model.add_design_var('camber_position', lower=22, upper=38, ref=30.0)
model.add_design_var('TSR', lower=3, upper=9, ref=6.0)

# Define the objective
model.add_objective('Cp', scaler=-1)  # Maximizing Cp

# Setup the optimization driver
prob.driver = om.ScipyOptimizeDriver()
prob.driver.options['optimizer'] = 'SLSQP'

# Setup the problem and run the optimization
prob.setup()
prob.run_driver()

# Print the results
print('Optimal results:')
print('Chord:', prob.get_val('chord'))
print('Twist:', prob.get_val('twist'))
print('Thickness:', prob.get_val('thickness'))
print('Camber:', prob.get_val('camber'))
print('Camber Position:', prob.get_val('camber_position'))
print('TSR:', prob.get_val('TSR'))
print('Maximized Cp:', prob.get_val('Cp'))

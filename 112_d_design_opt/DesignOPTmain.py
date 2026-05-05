import numpy as np
import openmdao.api as om
import pickle

# Step 1: Load the surrogate model from a pickle file
with open('turbinekrigingFeb25rev4.pkl', 'rb') as file:
    surrogate_model = pickle.load(file)


# Step 2: Create an OpenMDAO component that uses the surrogate model
class SurrogateComponent(om.ExplicitComponent):
    def setup(self):
        # Define inputs and outputs
        self.add_input('chord', 1.0)
        self.add_input('twist', 0.0)
        self.add_input('thickness', 12.0)
        self.add_input('camber', 6.0)
        self.add_input('camber_position', 36.0)
        self.add_input('TSR', 6.0)
        self.add_output('Cp', 0.0)

        # Optional: provide partial derivatives
        self.declare_partials('*', '*', method='fd')

    def compute(self, inputs, outputs):
        # Prepare input array for the surrogate model
        xt = np.array([[inputs['chord'].item(), inputs['twist'].item(), inputs['thickness'].item(),
                        inputs['camber'].item(), inputs['camber_position'].item(), inputs['TSR'].item()]])


        outputs['Cp'] = surrogate_model.predict_values(xt)


# Step 3: Set up the optimization problem
prob = om.Problem()
model = prob.model

# Add the component to the problem
model.add_subsystem('comp', SurrogateComponent(), promotes=['*'])

# Define the design variables (specify ranges)
model.add_design_var('chord', lower=0.8, upper=1.2)
model.add_design_var('twist', lower=-4.5, upper=4.5)
model.add_design_var('thickness', lower=10, upper=28)
model.add_design_var('camber', lower=3, upper=7)
model.add_design_var('camber_position', lower=25, upper=40)
model.add_design_var('TSR', lower=3, upper=9)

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

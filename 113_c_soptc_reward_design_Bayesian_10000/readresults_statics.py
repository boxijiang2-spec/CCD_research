import numpy as np

data = np.load('results_rccd_bo_adaptive.npz')
best_design = data['best_design']
# best_coeffdesign = data['best_coeffdesign']
# best_policy = data['best_policy']
# Vbest = data['Vbest']

print(best_design)
# print(best_coeffdesign)
# print(best_policy)
# print(Vbest)
import numpy as np
import pyDOE2 as doe

output_filepath = './sampled_data.csv'
loaded_data = np.loadtxt(output_filepath, delimiter=',', skiprows=1)
# np.savetxt(output_filepath, data_finalout, delimiter=',', header='Chord,Twist,Thickness,Camber,Camberp,tsr,cp', comments='', fmt='%0.4f')
chord = loaded_data[:,0]
twist = loaded_data[:,1]
thickness = loaded_data[:,2]
camber = loaded_data[:,3]
camberp = loaded_data[:,4]
tsr = loaded_data[:,5]
cp = loaded_data[:,6]

print(chord)


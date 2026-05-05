import csv
import numpy as np
import pickle
from smt.surrogate_models import KRG, KPLS
import xlsxwriter

with open('Effdataall200.csv', newline='') as csvfile:
    data = list(csv.reader(csvfile))

speed = []
torque = []
eff = []

for line in data:
    speed.append(float(line[0]))
    torque.append(float(line[1]))
    eff.append(float(line[2]))

num = len(eff)
xt = np.ones((num, 2))

xt[:, 0] = np.array(speed)
xt[:, 1] = np.array(torque)
yt = np.array(eff)

sm = KRG(theta0=[1e-2],
            corr="squar_exp",
            theta_bounds = [1e-2, 2.0],
            nugget=1e-8,
            print_global=False)

sm.set_training_values(xt, yt)
sm.train()

num1 = 101
num2 = 100

w = np.linspace(0.05, 1, num2)
t = np.linspace(0.05, 1, num1)

dataeff = [] # Data recorder for efficiency

for x in range(num1):
    xt2 = np.ones((num2, 2))
    xt2[:, 0] = w
    xt2[:, 1] = np.ones(num2) * t[x]
    y = sm.predict_values(xt2).T[-1]
    dataeff.append(y)

dataeff2 = np.array(dataeff)
# Write to excel

workbook = xlsxwriter.Workbook('arrays.xlsx')
worksheet = workbook.add_worksheet()

col = 0

for row, data in enumerate(dataeff2):
    worksheet.write_row(row, col, data)

workbook.close()

# Write to pickle
filename = "kriging.pkl"
with open(filename, "wb") as f:
   pickle.dump(sm, f)

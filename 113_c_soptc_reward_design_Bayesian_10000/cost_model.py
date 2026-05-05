import numpy as np

def calc_cost(fr, power, coste=0.15, cost0 =10000, h =1944):
    energyrevenue = coste * power * h/1000
    maintainance = fr * cost0
    reward = coste * power * h/1000 - fr * cost0
    return reward, energyrevenue, maintainance
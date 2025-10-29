import numpy as np
import matplotlib.pyplot as plt

# 实验数据
x = np.array([1,2,3,4,5,6,7,8,9,10])  # cm
x_err = 0.4  # cm

y = np.array([0.063,0.068,0.083,0.088,0.107,0.109,0.119,0.136,0.155,0.183])  # Ohm
y_err = 0.02  # Ohm

# 线性拟合
coefficients = np.polyfit(x, y, 1)
poly_eq = np.poly1d(coefficients)
y_fit = poly_eq(x)

# 绘图
plt.figure(figsize=(8,6))
plt.errorbar(x, y, xerr=x_err, yerr=y_err, fmt='o', label='Experimental data with error bars', capsize=3)
plt.plot(x, y_fit, 'r-', label=f'Best fit line: y = {coefficients[0]:.4f}x + {coefficients[1]:.4f}')
plt.xlabel('Length (cm)')
plt.ylabel('Resistance (Ohm)')
plt.title('Resistance vs Length with Best Fit Line and Error Bars')
plt.legend()
plt.grid(True)
plt.show()

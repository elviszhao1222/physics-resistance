import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Raw data: Voltage (V) and Current (A)
V = np.array([1.25, 1.55, 1.7, 1.8, 2.1, 2.2, 2.5, 2.6])
I = np.array([0.52, 0.38, 0.34, 0.30, 0.185, 0.32, 0.19, 0.125])

# Assume symmetric errors:
I_err = 0.05  # 5% error on current
V_err = 0.1  # 3% error on voltage

# Reshape V for sklearn LinearRegression
V_reshaped = V.reshape(-1, 1)

# Fit linear regression model
model = LinearRegression()
model.fit(V_reshaped, I)
I_fit = model.predict(V_reshaped)

# Calculate R^2
r_squared = model.score(V_reshaped, I)

# Best fit line parameters
slope = model.coef_[0]
intercept = model.intercept_
fit_func_str = f"I = {slope:.3f} * V + {intercept:.3f}"

# Plotting with error bars in both x and y
plt.figure(figsize=(8,6))
plt.errorbar(V, I, xerr=V_err, yerr=I_err, fmt='o', capsize=5, label='Data with error bars', color='black')

# Plot best fit line
V_line = np.linspace(min(V) - 0.1, max(V) + 0.1, 100)
I_line = slope * V_line + intercept
plt.plot(V_line, I_line, 'b-', label=f'Best fit line\n{fit_func_str}\n$R^2$ = {r_squared:.3f}')

# Annotate y-intercept on the graph
plt.annotate(f'Y-intercept = {intercept:.3f} A',
             xy=(0, intercept), xycoords='data',
             xytext=(0.2, intercept + 0.05), textcoords='data',
             arrowprops=dict(facecolor='red', shrink=0.05),
             fontsize=10, color='red')

# Titles and labels
plt.title('Voltage vs. Current with Error Bars and Best Fit Line')
plt.xlabel('Voltage (V)')
plt.ylabel('Current (A)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

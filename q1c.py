import numpy as np
import matplotlib.pyplot as plt


x = np.arange(1993, 2024+1, 1, dtype=float)
y = np.array([
    1.240e11, 1.700e11, 1.700e11, 3.680e11, 1.300e12, 1.300e12, 2.400e12, 4.900e12,
    7.200e12, 3.590e13, 3.590e13, 7.070e13, 2.806e14, 2.806e14, 4.782e14, 1.100e15,
    1.800e15, 2.600e15, 1.050e16, 1.760e16, 3.390e16, 3.390e16, 3.390e16, 9.300e16,
    9.300e16, 1.435e17, 1.486e17, 4.420e17, 4.420e17, 1.102e18, 1.194e18, 1.742e18
], dtype=float)

def qr_fit(xseg, yseg):
    A = np.column_stack([np.ones_like(xseg), xseg])
    b = np.log(yseg)
    Q, R = np.linalg.qr(A, mode='reduced')
    return np.linalg.solve(R, Q.T @ b)

split_year = 2012.0
m1, m2 = x <= split_year, x > split_year
alpha1, beta1 = qr_fit(x[m1], y[m1])
alpha2, beta2 = qr_fit(x[m2], y[m2])


xf1 = np.linspace(x[m1].min(), x[m1].max(), 200)
xf2 = np.linspace(x[m2].min(), x[m2].max(), 200)
yf1 = np.exp(alpha1 + beta1 * xf1)
yf2 = np.exp(alpha2 + beta2 * xf2)

fig, ax = plt.subplots()
ax.semilogy(x, y, 'o', label='Data')
ax.semilogy(xf1, yf1, '-', label=f'Fit ≤ {int(split_year)} (QR)')
ax.semilogy(xf2, yf2, '-', label=f'Fit > {int(split_year)} (QR)')
ax.axvline(split_year, linestyle='--', linewidth=1, label=f'Split at {int(split_year)}')
ax.set_title("Piecewise Exponential Fits (Semilog-y)")
ax.set_xlabel("Year")
ax.set_ylabel("Peak FLOPS (log scale)")
ax.grid(True, which='both')
ax.legend()
plt.tight_layout()
plt.show()

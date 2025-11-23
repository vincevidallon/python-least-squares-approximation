#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct  2 15:34:23 2025

@author: Vince Vidallon, Lily Chai
"""

import numpy as np
import matplotlib.pyplot as plt


year = np.arange(1993, 2024+1, 1, dtype=float)
flops_per_second = np.array([
	1.240e11, 1.700e11, 1.700e11, 3.680e11, 1.300e12, 1.300e12, 2.400e12, 4.900e12,
	7.200e12, 3.590e13, 3.590e13, 7.070e13, 2.806e14, 2.806e14, 4.782e14, 1.100e15,
	1.800e15, 2.600e15, 1.050e16, 1.760e16, 3.390e16, 3.390e16, 3.390e16, 9.300e16,
	9.300e16, 1.435e17, 1.486e17, 4.420e17, 4.420e17, 1.102e18, 1.194e18, 1.742e18
])

fig, ax = plt.subplots()
ax.semilogy(year, flops_per_second, marker='o', linestyle='-')
ax.set_title("World's fastest supercomputer peak performance (1993 - 2024)")
ax.set_xlabel("Year")
ax.set_ylabel("Peak FLOPS (log scale)")
ax.grid(True, which='both')
plt.tight_layout()
plt.show()
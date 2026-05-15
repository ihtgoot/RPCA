import sys
import os
import cv2
import numpy as np
import time
from pathlib import Path

# Add build directory for C++ module
sys.path.append("./build")

try:
    import rpca_module
except ImportError:
    print("Error: Could not import rpca_module. Please build it first.")
    sys.exit(1)

# --- Python Port ---
def solve_rpca_python(D, lambd, tol=1e-7):
    m, n = D.shape
    L = np.zeros((m, n))
    S = np.zeros((m, n))
    Y = np.zeros((m, n))
    norm_D = np.linalg.norm(D)
    mu = 1.25 / norm_D if norm_D > 0 else 1.25
    rho = 1.1
    for i in range(1000):
        temp_S = D - L + (Y / mu)
        S = np.sign(temp_S) * np.maximum(np.abs(temp_S) - lambd / mu, 0)
        temp_L = D - S + (Y / mu)
        u, s, vh = np.linalg.svd(temp_L, full_matrices=False)
        s_shrink = np.maximum(s - (1.0 / mu), 0)
        L = (u * s_shrink) @ vh
        error = D - L - S
        Y = Y + mu * error
        mu *= rho
        if np.linalg.norm(error) / norm_D < tol:
            break
    return L

def main():
    # Load images
    img1 = cv2.imread("0011.png", cv2.IMREAD_COLOR)
    img2 = cv2.imread("0012.png", cv2.IMREAD_COLOR)
    img3 = cv2.imread("0013.png", cv2.IMREAD_COLOR)

    if img1 is None:
        print("Failed to load images.")
        return

    # Prepare matrix D (786432 x 3)
    D = np.stack([img1.flatten(), img2.flatten(), img3.flatten()], axis=1).astype(np.float64)
    lambd = 1.0 / np.sqrt(D.shape[0])

    print(f"Matrix shape: {D.shape}")
    print("-" * 40)

    # --- Test C++ Speed ---
    # We pass [D] to match the batch interface
    print("Running C++ RPCA...")
    start_cpp = time.time()
    results_cpp = rpca_module.process_batch([D])
    end_cpp = time.time()
    cpp_time = end_cpp - start_cpp
    print(f"C++ Time: {cpp_time:.4f} seconds")

    # --- Test Python Speed ---
    print("Running Python RPCA...")
    start_py = time.time()
    result_py = solve_rpca_python(D, lambd)
    end_py = time.time()
    py_time = end_py - start_py
    print(f"Python Time: {py_time:.4f} seconds")

    # --- Results ---
    print("-" * 40)
    speedup = py_time / cpp_time if cpp_time > 0 else 0
    print(f"C++ is {speedup:.2f}x faster than Python.")
    
    # Check if results are similar
    diff = np.linalg.norm(results_cpp[0] - result_py) / np.linalg.norm(results_cpp[0])
    print(f"Relative difference between results: {diff:.2e}")

if __name__ == "__main__":
    main()

import sys
import os
import cv2
import numpy as np
import time
from multiprocessing import Pool

# Add build directory for C++ module
sys.path.append("./build")
import rpca_module

# --- Hyper-Optimized Python Port ---
def solve_rpca_hyper_opt(D, lambd=None, tol=1e-7, max_iter=1000):
    m, n = D.shape
    if lambd is None: lambd = 1.0 / np.sqrt(m)
    L, S, Y = np.zeros((m, n)), np.zeros((m, n)), np.zeros((m, n))
    norm_D = np.linalg.norm(D)
    mu = 1.25 / norm_D if norm_D > 0 else 1.25
    rho = 1.1
    for i in range(max_iter):
        temp_S = D - L + (Y / mu)
        S = np.sign(temp_S) * np.maximum(np.abs(temp_S) - lambd / mu, 0)
        A = D - S + (Y / mu)
        C = A.T @ A
        eig_vals, V = np.linalg.eigh(C)
        sigmas = np.sqrt(np.maximum(eig_vals, 0))
        s_shrink = np.maximum(sigmas - (1.0 / mu), 0)
        ratios = np.zeros_like(s_shrink)
        mask = sigmas > 1e-12
        ratios[mask] = s_shrink[mask] / sigmas[mask]
        P = (V * ratios) @ V.T
        L = A @ P
        error = D - L - S
        Y = Y + mu * error
        mu *= rho
        if np.linalg.norm(error) / norm_D < tol: break
    return L

def main():
    # Load images and prepare a batch of 10 samples
    img1 = cv2.imread("0011.png", cv2.IMREAD_COLOR)
    img2 = cv2.imread("0012.png", cv2.IMREAD_COLOR)
    img3 = cv2.imread("0013.png", cv2.IMREAD_COLOR)
    if img1 is None: return

    D = np.stack([img1.flatten(), img2.flatten(), img3.flatten()], axis=1).astype(np.float64)
    
    batch_size = 10
    batch_D = [D.copy() for _ in range(batch_size)]
    
    print(f"Batch size: {batch_size} samples")
    print("-" * 40)

    # --- C++ Batch Speed (OpenMP) ---
    print(f"Running C++ Batch (OpenMP)...")
    start_cpp = time.time()
    results_cpp = rpca_module.process_batch(batch_D)
    end_cpp = time.time()
    cpp_time = end_cpp - start_cpp
    print(f"C++ Batch Time: {cpp_time:.4f} seconds ({cpp_time/batch_size:.4f}s per image)")

    # --- Python Batch Speed (Multiprocessing + Hyper-Opt) ---
    print(f"Running Python Batch (Multiprocessing + Hyper-Opt)...")
    start_py = time.time()
    # Using all available cores
    with Pool(os.cpu_count()) as pool:
        results_py = pool.map(solve_rpca_hyper_opt, batch_D)
    end_py = time.time()
    py_time = end_py - start_py
    print(f"Python Batch Time: {py_time:.4f} seconds ({py_time/batch_size:.4f}s per image)")

    print("-" * 40)
    speedup = cpp_time / py_time if py_time > 0 else 0
    if speedup > 1:
        print(f"C++ is {speedup:.2f}x faster for batches.")
    else:
        print(f"Python (Hyper-Opt) is {1/speedup:.2f}x faster for batches!")

if __name__ == "__main__":
    main()

import numpy as np
import cv2
import time

def solve_rpca_hyper_opt(D, lambd, tol=1e-7, max_iter=1000):
    """
    Hyper-optimized RPCA for tall-thin matrices (m >> n).
    Uses the A^T A trick to avoid large SVDs.
    """
    m, n = D.shape
    L = np.zeros((m, n))
    S = np.zeros((m, n))
    Y = np.zeros((m, n))
    norm_D = np.linalg.norm(D)
    mu = 1.25 / norm_D if norm_D > 0 else 1.25
    rho = 1.1
    
    for i in range(max_iter):
        # 1. Solve for S (Sparse)
        temp_S = D - L + (Y / mu)
        S = np.sign(temp_S) * np.maximum(np.abs(temp_S) - lambd / mu, 0)
        
        # 2. Solve for L (Low-rank) - Hyper Optimized
        # We need SVT of temp_L = D - S + (Y / mu)
        A = D - S + (Y / mu)
        
        # Compute A.T @ A (nxn, here 3x3)
        # This is the bottleneck, but much faster than full SVD
        C = A.T @ A
        
        # Eigenvalue decomposition of 3x3 matrix
        eig_vals, V = np.linalg.eigh(C)
        
        # Singular values are sqrt of eigenvalues (clamped to 0)
        sigmas = np.sqrt(np.maximum(eig_vals, 0))
        
        # Apply shrinkage to singular values
        s_shrink = np.maximum(sigmas - (1.0 / mu), 0)
        
        # Construct the 3x3 projection matrix: V @ diag(s_shrink / sigmas) @ V.T
        # Note: handle sigmas close to 0
        ratios = np.zeros_like(s_shrink)
        mask = sigmas > 1e-12
        ratios[mask] = s_shrink[mask] / sigmas[mask]
        
        # P = V @ diag(ratios) @ V.T
        P = (V * ratios) @ V.T
        
        # L = A @ P
        L = A @ P
        
        # 3. Update dual variable Y and penalty mu
        error = D - L - S
        Y = Y + mu * error
        mu *= rho
        
        if np.linalg.norm(error) / norm_D < tol:
            break
            
    return L

def main():
    img1 = cv2.imread("0011.png", cv2.IMREAD_COLOR)
    img2 = cv2.imread("0012.png", cv2.IMREAD_COLOR)
    img3 = cv2.imread("0013.png", cv2.IMREAD_COLOR)
    if img1 is None: return

    D = np.stack([img1.flatten(), img2.flatten(), img3.flatten()], axis=1).astype(np.float64)
    lambd = 1.0 / np.sqrt(D.shape[0])

    print(f"Running Hyper-Optimized Python RPCA...")
    start = time.time()
    L = solve_rpca_hyper_opt(D, lambd)
    end = time.time()
    print(f"Hyper-Optimized Time: {end - start:.4f} seconds")
    
    # Save result
    clean_img = L.mean(axis=1).reshape(img1.shape)
    clean_img = np.clip(clean_img, 0, 255).astype(np.uint8)
    cv2.imwrite("clean_hyper.png", clean_img)

if __name__ == "__main__":
    main()

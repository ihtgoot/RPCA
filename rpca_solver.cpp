#include <Eigen/Dense>
#include <Eigen/SVD>       // BDCSVD lives here
#include <algorithm>
#include <cmath>

using namespace Eigen;

// Soft-thresholding operator (Shrinkage)
double soft_threshold(double x, double epsilon) {
    if (x > epsilon) return x - epsilon;
    if (x < -epsilon) return x + epsilon;
    return 0.0;
}


MatrixXd solve_rpca(const MatrixXd& D, double lambda, double tol = 1e-7) {
    int m = D.rows();
    int n = D.cols();
    
    MatrixXd L = MatrixXd::Zero(m, n);
    MatrixXd S = MatrixXd::Zero(m, n);
    MatrixXd Y = MatrixXd::Zero(m, n);
    
    double mu = 1.25 / D.norm(); 
    double rho = 1.1; 
    
    for (int iter = 0; iter < 1000; ++iter) {
        // 1. Solve for S: S = Shrink(D - L + Y/mu, lambda/mu)
        MatrixXd temp_S = D - L + (Y / mu);
        S = temp_S.unaryExpr([&](double x) { return soft_threshold(x, lambda / mu); });

        // 2. Solve for L: Hyper-Optimized A^T A trick
        MatrixXd A = D - S + (Y / mu);
        // Since A is m x 3, C is 3 x 3
        Matrix3d C = A.transpose() * A;
        
        // Fast Eigenvalue Decomposition for 3x3 symmetric matrix
        SelfAdjointEigenSolver<Matrix3d> eigensolver(C);
        Vector3d eigvals = eigensolver.eigenvalues();
        Matrix3d V = eigensolver.eigenvectors();
        
        // Compute ratios for singular value thresholding
        Vector3d ratios = Vector3d::Zero();
        for(int j=0; j<3; ++j) {
            double sigma = std::sqrt(std::max(eigvals(j), 0.0));
            if (sigma > 1e-12) {
                double s_shrink = std::max(sigma - (1.0 / mu), 0.0);
                ratios(j) = s_shrink / sigma;
            }
        }
        
        // L = A * (V * ratios.asDiagonal() * V.transpose())
        L = A * (V * ratios.asDiagonal() * V.transpose());

        // 3. Update dual variable Y and penalty mu
        MatrixXd error = D - L - S;
        Y = Y + mu * error;
        mu *= rho;

        // Check for convergence
        if (error.norm() / D.norm() < tol) break;
    }
    return L; // Return the Low-Rank (clean) 
}
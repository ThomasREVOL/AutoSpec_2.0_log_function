import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt

# --- 1. Helper: Trace Leading Coefficient ---
def get_theoretical_leading_coeff(coefficients):
    """
    Calculates the leading coefficient of the polynomial P(y) by tracing
    the recurrence relation purely on the highest degree term.
    """
    # Base case: P(y) starts as 'y', so coeff is 1.0
    leading_coeff = 1.0
    
    for coeffs in coefficients:
        gamma, eta, alpha, beta, norm_factor = coeffs
        
        # Apply the same scaling as in the evaluation function
        scale = 1.0 / (norm_factor + 1e-8)
        beta_scaled = beta * scale
        
        # The recurrence is: P_new = ... + beta * y * P_old
        # Only the beta term increases the degree.
        leading_coeff *= beta_scaled
        
    return leading_coeff

# --- 2. The Theoretical Objective ---
def objective_minimal_norm(params, coefficients, func_ptr, degree, leading_coeff_P):
    c1, c2 = params
    if c1 < 1e-4: return 1e6 # Scale constraint
    
    # A. Calculate the Theoretical Minimum Max-Value for this Window
    # The polynomial Q(x) = P(c1*x + c2) has leading coeff: K = a_N * (c1)^N
    # The minimal possible max-norm for this K is: |K| / 2^(N-1)
    
    K = leading_coeff_P * (c1 ** degree)
    theoretical_min_max = np.abs(K) / (2.0 ** (degree - 1))
    # theoretical_min_max = np.abs(K)
    
    if theoretical_min_max < 1e-12: return 1e6

    # B. Calculate Actual Max Value on [-1, 1]
    # Use coarse grid for optimization speed
    x_grid = np.linspace(-1, 1, 200)
    y_grid = c1 * x_grid + c2
    p_abs = np.abs(func_ptr(y_grid, coefficients))
    actual_max = np.max(p_abs)
    
    # C. The Ratio (Should be 1.0 if Chebyshev)
    # We define the error as deviation from 1.0
    ratio = actual_max / theoretical_min_max
    
    # We optimize for ratio -> 1.0
    # Note: Mathematically ratio >= 1.0 always.
    # return np.abs(ratio - 1.0)
    return np.abs(ratio)

# --- 3. The Verifier ---
def verify_chebyshev_minimal_norm(coefficients, func_ptr, degree):
    print(f"\n--- Minimal Norm Verification (Degree {degree}) ---")
    
    # 1. Compute Expected properties
    a_N = get_theoretical_leading_coeff(coefficients)
    print(f"1. Theoretical Leading Coeff (a_N): {a_N:.6f}")
    
    # 2. Optimize the Window (Minimize the Norm Ratio)
    # This finds the c1, c2 that makes the polynomial look most like Chebyshev
    # Grid search initialization (Scanner)
    best_x0 = [1.0, 0.0]
    best_score = 1e9
    
    scales = np.linspace(0.5, 3.0, 50)
    shifts = np.linspace(-1.5, 1.5, 50)
    
    for s in scales:
        for t in shifts:
            score = objective_minimal_norm([s, t], coefficients, func_ptr, degree, a_N)
            if score < best_score:
                best_score = score
                best_x0 = [s, t]
    
    # Fine tune
    res = minimize(
        objective_minimal_norm,
        x0=best_x0,
        args=(coefficients, func_ptr, degree, a_N),
        method='Nelder-Mead',
        tol=1e-5
    )
    
    c1_opt, c2_opt = res.x
    final_deviation = res.fun

    cheb_min = 2.0 ** (degree - 1)
    
    # 3. Final Verification
    # final_ratio = final_deviation + 1.0 # Restore the ratio
    final_ratio = final_deviation
    final_error = (final_deviation - 1) / cheb_min
    
    print(f"2. Optimization Results:")
    print(f"   Window: y = {c1_opt:.4f}x + {c2_opt:.4f}")
    print(f"   Computed Ratio: {final_ratio:.6f} (Target: 1.000000)")
    print(f"   Final Error (w.r.t Chebyshev Min): {final_error:.6f}")
    
    # Threshold: We allow a small deviation (e.g. 1-2%) for numerical noise
    if abs(final_ratio - 1.0) < 0.02:
        print("✅ PASSED: Polynomial satisfies the Minimax Norm property.")
    else:
        print("❌ FAILED: Polynomial is suboptimal (Ratio > 1.0).")
        print("   (The polynomial oscillates too high compared to a true Chebyshev).")

    return final_ratio

# --- 4. Function Implementation (Same as before) ---
def evaluate_custom_polynomial(y_values, coefficients):
    y_values = np.atleast_1d(y_values)
    dim = y_values.shape[0]
    v = np.zeros(dim * 3)
    v[:dim] = y_values
    v[dim : 2 * dim] = 1.0
    v[2 * dim :] = 1.0

    for coeffs in coefficients:
        gamma, eta, alpha, beta, norm_factor = coeffs
        scale = 1.0 / (norm_factor + 1e-8)
        gamma *= scale; eta *= scale; alpha *= scale; beta *= scale

        v_p1 = v[:dim]; v_p2 = v[dim : 2 * dim]; v_p3 = v[2 * dim :]
        new_v_p1 = gamma * v_p3 + eta * v_p2 + alpha * v_p1 + beta * y_values * v_p1
        new_v_p2 = v_p1; new_v_p3 = v_p3
        v = np.concatenate([new_v_p1, new_v_p2, new_v_p3], axis=0)

    return v[:dim]

# --- 5. Test Cases ---
if __name__ == "__main__":
    
    # Helper to generate T_n coefficients
    # T_{n+1} = 2x T_n - T_{n-1}
    # Corresponds to gamma=0, eta=-1, alpha=0, beta=2, norm=1
    def get_chebyshev_coeffs(degree):
        coeffs = []
        for _ in range(degree - 1):
            coeffs.append([0.0, -1.0, 0.0, 2.0, 1.0]) 
        return np.array(coeffs)

    # TEST 1: True Chebyshev T_5
    # Since P starts as T_1 (y), we need 4 steps to get to T_5.
    print("[TEST 1: Standard Chebyshev T_5]")
    cheb_coeffs = get_chebyshev_coeffs(5)
    verify_chebyshev_minimal_norm(cheb_coeffs, evaluate_custom_polynomial, degree=5)
    
    # TEST 2: Your Learned Coefficients (Degree 21)
    print("\n[TEST 2: Learned Coefficients]")
    coeffs = np.array([
        [-0.8800228 , -0.06883016,  1.9898187 , -1.2478101 , -0.3081843 ],
        [ 0.16188008, -0.7355295 , -0.5834697 ,  1.591349  , -0.18540287],
        [ 0.8143293 , -0.5684297 ,  0.86690134, -2.1784673 ,  0.37025508],
        [-0.97957736,  0.664523  , -0.99156815,  2.4180474 , -0.4751284 ],
        [-1.0436416 ,  0.5117892 , -0.9701724 ,  2.3489585 , -0.45455736],
        [-1.242707  ,  0.6006855 , -1.1172537 ,  2.6663883 , -0.53966826],
        [-1.0660459 ,  0.50742126, -0.9699376 ,  2.3452957 , -0.45636097],
        [ 1.1240791 , -0.5128081 ,  0.9767975 , -2.3655267 ,  0.42394608],
        [-1.1482549 ,  0.49477756, -0.857004  ,  2.0711207 , -0.27080634],
        [ 1.6605854 , -0.6209795 ,  0.7930998 , -1.890358  ,  0.55926794]]
    )

    # coeffs = np.random.randn(10, 5)  # Example random coefficients for testing

    nn_final_ratio = verify_chebyshev_minimal_norm(coeffs, evaluate_custom_polynomial, degree=coeffs.shape[0] + 1)
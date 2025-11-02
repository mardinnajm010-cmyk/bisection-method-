

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def f(x):
    """
    Define the function f(x) = x³ - 4x² + 6x - 2
    """
    return x**3 - 4*x**2 + 6*x - 2

def bisection_method(f, a, b, tol=1e-6, max_iter=100):
    """
    Bisection Method Implementation
    
    Parameters:
    -----------
    f : function
        The function for which we want to find the root
    a : float
        Lower bound of the interval
    b : float
        Upper bound of the interval
    tol : float
        Tolerance for convergence (default: 1e-6)
    max_iter : int
        Maximum number of iterations (default: 100)
    
    Returns:
    --------
    root : float
        Approximate root of the function
    iterations_data : list
        List of dictionaries containing iteration data
    """
    
    # Check if the function has opposite signs at the endpoints
    if f(a) * f(b) > 0:
        raise ValueError("f(a) and f(b) must have opposite signs")
    
    iterations_data = []
    
    for i in range(max_iter):
        # Calculate midpoint
        c = (a + b) / 2
        
        # Store iteration data
        iterations_data.append({
            'Iteration': i,
            'a': a,
            'c': c,
            'b': b,
            'f(a)': f(a),
            'f(c)': f(c),
            'f(b)': f(b),
            'Error': abs(b - a)
        })
        
        # Check for convergence
        if abs(f(c)) < tol or abs(b - a) < tol:
            print(f"\nConverged in {i+1} iterations!")
            print(f"Root: {c:.10f}")
            print(f"f(root): {f(c):.10e}")
            return c, iterations_data
        
        # Update interval
        if f(a) * f(c) < 0:
            b = c
        else:
            a = c
    
    print(f"\nMaximum iterations ({max_iter}) reached")
    return c, iterations_data

def plot_function_and_root(f, root, a, b):
    """
    Plot the function and mark the root
    """
    x = np.linspace(a - 0.5, b + 0.5, 1000)
    y = f(x)
    
    plt.figure(figsize=(10, 6))
    plt.plot(x, y, 'b-', linewidth=2, label='f(x) = x³ - 4x² + 6x - 2')
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    plt.axvline(x=0, color='k', linestyle='--', alpha=0.3)
    plt.plot(root, f(root), 'ro', markersize=10, label=f'Root ≈ {root:.6f}')
    plt.grid(True, alpha=0.3)
    plt.xlabel('x', fontsize=12)
    plt.ylabel('f(x)', fontsize=12)
    plt.title('Bisection Method: Root Finding', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.show()

def plot_convergence(iterations_data):
    """
    Plot the convergence behavior
    """
    df = pd.DataFrame(iterations_data)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot error vs iteration
    ax1.semilogy(df['Iteration'], df['Error'], 'b-o', linewidth=2, markersize=6)
    ax1.set_xlabel('Iteration', fontsize=12)
    ax1.set_ylabel('Error (log scale)', fontsize=12)
    ax1.set_title('Convergence: Error vs Iteration', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Plot f(c) vs iteration
    ax2.plot(df['Iteration'], abs(df['f(c)']), 'r-o', linewidth=2, markersize=6)
    ax2.set_xlabel('Iteration', fontsize=12)
    ax2.set_ylabel('|f(c)|', fontsize=12)
    ax2.set_title('Function Value at Midpoint', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')
    
    plt.tight_layout()
    plt.show()

# Main execution
if __name__ == "__main__":
    print("=" * 60)
    print("BISECTION METHOD FOR ROOT FINDING")
    print("=" * 60)
    print("Equation: f(x) = x³ - 4x² + 6x - 2")
    print("=" * 60)
    
    # Define interval [a, b]
    a = 0.0
    b = 2.0
    tolerance = 1e-6
    
    print(f"\nInitial interval: [{a}, {b}]")
    print(f"f({a}) = {f(a):.6f}")
    print(f"f({b}) = {f(b):.6f}")
    print(f"Tolerance: {tolerance}")
    
    # Apply bisection method
    root, iterations_data = bisection_method(f, a, b, tol=tolerance)
    
    # Display results in a table
    df = pd.DataFrame(iterations_data)
    print("\n" + "=" * 60)
    print("ITERATION TABLE")
    print("=" * 60)
    print(df.to_string(index=False))
    
    # Plot results
    plot_function_and_root(f, root, a, b)
    plot_convergence(iterations_data)

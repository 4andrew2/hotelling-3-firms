import numpy as np
import pickle
import matplotlib.pyplot as plt
from pathlib import Path
from cases import CASE_FUNCTIONS
import multiprocessing as mp
from functools import partial

GRID_SIZE = 50
SEARCH_GRID = 1001
VIZ_DIR = Path("visualizations")


def find_optimal_f3_bruteforce(f_1, f_2, profit_func):
    """Find optimal f_3 using brute-force search."""
    f3_candidates = np.linspace(0, 1, SEARCH_GRID)
    profits = np.array([profit_func(f_1, f_2, f_3)[2] for f_3 in f3_candidates])
    best_idx = np.argmax(profits)
    return f3_candidates[best_idx], profits[best_idx]


def calculate_grid_row(i_f1, f_1_values, f_2_values, profit_func):
    """Calculate one row of the grid (parallelizable)."""
    f_1 = f_1_values[i_f1]
    n = len(f_2_values)
    opt_f3_row = np.zeros(n)
    max_p3_row = np.zeros(n)
    
    for j, f_2 in enumerate(f_2_values):
        opt_f3, max_p3 = find_optimal_f3_bruteforce(f_1, f_2, profit_func)
        opt_f3_row[j] = opt_f3
        max_p3_row[j] = max_p3
    
    return i_f1, opt_f3_row, max_p3_row


def generate_case_data(case_num, profit_func):
    """Generate best_profits.pkl for a case."""
    case_dir = VIZ_DIR / f"case_{case_num}"
    case_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"CASE {case_num}")
    print(f"{'='*70}")
    
    f_1_values = np.linspace(0, 1, GRID_SIZE)
    f_2_values = np.linspace(0, 1, GRID_SIZE)
    
    optimal_f_3 = np.zeros((GRID_SIZE, GRID_SIZE))
    max_profit_3 = np.zeros((GRID_SIZE, GRID_SIZE))
    
    # Parallel computation
    print(f"Computing optimal f_3 responses (brute-force: {SEARCH_GRID} points)...")
    with mp.Pool() as pool:
        worker = partial(calculate_grid_row, f_1_values=f_1_values, 
                        f_2_values=f_2_values, profit_func=profit_func)
        results = pool.map(worker, range(GRID_SIZE))
    
    for i, opt_f3_row, max_p3_row in results:
        optimal_f_3[i, :] = opt_f3_row
        max_profit_3[i, :] = max_p3_row
    
    # Save as dictionary
    data = {}
    for i, f_1 in enumerate(f_1_values):
        for j, f_2 in enumerate(f_2_values):
            data[(f_1, f_2)] = {
                'optimal_f_3': optimal_f_3[i, j],
                'max_profit_3': max_profit_3[i, j]
            }
    
    pkl_path = case_dir / "best_profits.pkl"
    with open(pkl_path, 'wb') as f:
        pickle.dump(data, f)
    print(f"Saved: {pkl_path}")
    
    return f_1_values, f_2_values, optimal_f_3, max_profit_3


def visualize_case(case_num, f_1_values, f_2_values, optimal_f_3, max_profit_3):
    case_dir = VIZ_DIR / f"case_{case_num}"
    
    # Optimal f_3 positions
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(optimal_f_3, origin='lower', extent=[0, 1, 0, 1], 
                   cmap='viridis', aspect='auto')
    ax.set_xlabel('f_2')
    ax.set_ylabel('f_1')
    ax.set_title(f'Case {case_num}: Optimal f_3 Position')
    plt.colorbar(im, ax=ax, label='Optimal f_3')
    plt.savefig(case_dir / 'optimal_f3_positions.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Max profits
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(max_profit_3, origin='lower', extent=[0, 1, 0, 1],
                   cmap='hot', aspect='auto')
    ax.set_xlabel('f_2')
    ax.set_ylabel('f_1')
    ax.set_title(f'Case {case_num}: Maximum Profit for Firm 3')
    plt.colorbar(im, ax=ax, label='Max Profit')
    plt.savefig(case_dir / 'max_profits.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3D surface
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    F1, F2 = np.meshgrid(f_1_values, f_2_values)
    ax.plot_surface(F1, F2, max_profit_3.T, cmap='viridis', alpha=0.9)
    ax.set_xlabel('f_1')
    ax.set_ylabel('f_2')
    ax.set_zlabel('Max Profit (Firm 3)')
    ax.set_title(f'Case {case_num}: Profit Surface')
    plt.savefig(case_dir / '3d_profit_surface.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Created visualizations in {case_dir}/")


def calculate_equilibrium(case_num, profit_func):
    case_dir = VIZ_DIR / f"case_{case_num}"
    pkl_path = case_dir / "best_profits.pkl"
    
    print(f"\nCalculating equilibrium for Case {case_num} (brute-force)...")
    
    with open(pkl_path, 'rb') as f:
        best_profits = pickle.load(f)
    
    # Extract grid
    keys = list(best_profits.keys())
    f_1_vals = sorted(set(k[0] for k in keys))
    f_2_vals = sorted(set(k[1] for k in keys))
    
    n = len(f_1_vals)
    
    opt_f3_grid = np.zeros((n, n))
    opt_f3_grid = np.zeros((n, n))
    for i, f_1 in enumerate(f_1_vals):
        for j, f_2 in enumerate(f_2_vals):
            opt_f3_grid[i, j] = best_profits[(f_1, f_2)]['optimal_f_3']
    
    best_f2 = np.zeros(n)
    best_p2 = np.zeros(n)
    
    for i, f_1 in enumerate(f_1_vals):
        max_profit = -1
        best_f2_idx = 0
        
        for j, f_2 in enumerate(f_2_vals):
            f_3 = opt_f3_grid[i, j]
            p1, p2, p3 = profit_func(f_1, f_2, f_3)
            
            if p2 > max_profit:
                max_profit = p2
                best_f2_idx = j
        
        best_f2[i] = f_2_vals[best_f2_idx]
        best_p2[i] = max_profit
    
    n_half = n // 2
    for i in range(n_half):
        j = n - 1 - i
        best_f2[i] = 1 - best_f2[j]
        best_f2[j] = 1 - best_f2[i]
        best_p2[i] = best_p2[j]
    
    final_f3 = np.zeros(n)
    final_p1 = np.zeros(n)
    final_p2 = np.zeros(n)
    final_p3 = np.zeros(n)
    
    for i in range(n):
        f_1 = f_1_vals[i]
        f_2 = best_f2[i]
        
        j = np.argmin(np.abs(np.array(f_2_vals) - f_2))
        f_3 = opt_f3_grid[i, j]
        final_f3[i] = f_3
        
        p1, p2, p3 = profit_func(f_1, f_2, f_3)
        final_p1[i] = p1
        final_p2[i] = p2
        final_p3[i] = p3
    
    eq_data = {
        'f_1': np.array(f_1_vals),
        'best_f_2': best_f2,
        'final_f_3': final_f3,
        'profit_1': final_p1,
        'profit_2': final_p2,
        'profit_3': final_p3
    }
    
    with open(case_dir / 'equilibrium.pkl', 'wb') as f:
        pickle.dump(eq_data, f)
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    ax = axes[0]
    ax.plot(f_1_vals, best_f2, label='f_2 (Firm 2)', linewidth=2)
    ax.plot(f_1_vals, final_f3, label='f_3 (Firm 3)', linewidth=2)
    ax.plot(f_1_vals, f_1_vals, 'k--', alpha=0.3, label='f_1 (reference)')
    ax.set_xlabel('f_1 (Firm 1 position)')
    ax.set_ylabel('Position')
    ax.set_title(f'Case {case_num}: Equilibrium Strategies')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax = axes[1]
    ax.plot(f_1_vals, final_p1, label='Profit 1', linewidth=2)
    ax.plot(f_1_vals, final_p2, label='Profit 2', linewidth=2)
    ax.plot(f_1_vals, final_p3, label='Profit 3', linewidth=2)
    ax.set_xlabel('f_1 (Firm 1 position)')
    ax.set_ylabel('Profit')
    ax.set_title(f'Case {case_num}: Equilibrium Profits')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(case_dir / 'equilibrium.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved equilibrium to {case_dir}/")


def main():
    print("\n" + "="*70)
    print("3-POINT HOTELLING MODEL")
    print("="*70)
    
    equilibria = {}
    
    for case_num in [1, 2, 3, 4]:
        profit_func = CASE_FUNCTIONS[f'case{case_num}']
        
        f_1_vals, f_2_vals, opt_f3, max_p3 = generate_case_data(case_num, profit_func)
        visualize_case(case_num, f_1_vals, f_2_vals, opt_f3, max_p3)
        calculate_equilibrium(case_num, profit_func)
        
        case_dir = VIZ_DIR / f"case_{case_num}"
        with open(case_dir / 'equilibrium.pkl', 'rb') as f:
            equilibria[case_num] = pickle.load(f)
    
    print("\n" + "="*70)
    print("OPTIMAL EQUILIBRIUM STRATEGIES")
    print("="*70)
    
    for case_num in [1, 2, 3, 4]:
        eq = equilibria[case_num]
        best_idx = np.argmax(eq['profit_1'])
        f1_opt = eq['f_1'][best_idx]
        f2_opt = eq['best_f_2'][best_idx]
        f3_opt = eq['final_f_3'][best_idx]
        p1_opt = eq['profit_1'][best_idx]
        p2_opt = eq['profit_2'][best_idx]
        p3_opt = eq['profit_3'][best_idx]
        
        print(f"\nCase {case_num}:")
        print(f"  Positions: f1={f1_opt:.4f}, f2={f2_opt:.4f}, f3={f3_opt:.4f}")
        print(f"  Profits:   p1={p1_opt:.4f}, p2={p2_opt:.4f}, p3={p3_opt:.4f}")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    main()

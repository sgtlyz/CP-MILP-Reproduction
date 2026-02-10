import matplotlib.pyplot as plt
import numpy as np
from solvers import BaselineSolver, CPMILPSolver
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle

def run_simulation():
    starts = [[2, 3], [32, 5], [2, 10], [30, 10], [10, 10], [32, 17]]
    goals = [[32, 2], [3, 3], [25, 10], [10, 8], [5, 18], [25, 3]]
    obstacles = [
        [5, 7, 5, 15],
        [5, 15, 13, 15],
        [11, 15, 9, 11],
        [5, 15, 5, 7],
        [13, 15, 5, 11],
        
        [18, 20, 5, 15],
        [18, 28, 13, 15],
        [18, 28, 5, 7]
    ]
    T = 100
    M = 100

    # 1. Baseline Solver
    print("Running Baseline Multi-Agent Solver...")
    base_solver = BaselineSolver(starts, goals, obstacles, T, M)
    x_base, u_base, t_base, obj_base, gap_base = base_solver.solve()

    # 2. CP-MILP Solver
    print("Running CP-MILP Multi-Agent Solver...")
    cp_solver = CPMILPSolver(starts, goals, obstacles, T, M)
    x_cp, v_cp, beta_cp, t_cp, obj_cp, gap_cp = cp_solver.solve()

    if x_base is not None and x_cp is not None:
        print(f"Baseline Runtime: {t_base:.4f}s, Objective: {obj_base:.4f}, Gap: {gap_base:.2f}%")
        print(f"CP-MILP Runtime: {t_cp:.4f}s, Objective: {obj_cp:.4f}, Gap: {gap_cp:.2f}%")
        print("Generating animation...")
        
        create_animation(x_cp, obstacles, starts, goals, obj_cp, gap_cp)
        print("Animation saved as 'visualization/cp_milp_animation.gif'")
    else:
        print("Solver failed.")

def create_animation(x_cp, obstacles, starts, goals, obj_cp, gap_cp):
    fig, ax = plt.subplots(figsize=(8, 6))
    num_agents = len(starts)
    T = x_cp.shape[1] - 1
    colors = ['blue', 'green', 'red', 'cyan', 'magenta', 'orange', 'black']

    def update(frame):
        ax.clear()
        for obs in obstacles:
            rect = Rectangle((obs[0], obs[2]), obs[1]-obs[0], obs[3]-obs[2], color='gray', alpha=0.5)
            ax.add_patch(rect)
        
        for i in range(num_agents):
            ax.plot(starts[i][0], starts[i][1], 'x', color=colors[i % len(colors)])
            ax.plot(goals[i][0], goals[i][1], 'o', color=colors[i % len(colors)], fillstyle='none')
            
            ax.plot(x_cp[i, :frame+1, 0], x_cp[i, :frame+1, 1], '-', color=colors[i % len(colors)], alpha=0.3)
            size = 0.5
            rect = Rectangle((x_cp[i, frame, 0] - size/2, x_cp[i, frame, 1] - size/2), size, size, 
                                 color=colors[i % len(colors)], alpha=0.8, label=f"Agent {i}")
            ax.add_patch(rect)

        ax.set_title(f"CP-MILP (T={frame}, Obj={obj_cp:.2f}, Gap={gap_cp:.2f}%)")
        ax.set_xlim(0, 35)
        ax.set_ylim(0, 20)
        ax.set_aspect('equal')
        ax.grid(True)

        return []

    anim = FuncAnimation(fig, update, frames=T+1, interval=200)
    try:
        anim.save('visualization/cp_milp_animation.gif', writer='pillow')
    except Exception as e:
        print(f"Error saving GIF: {e}. Ensure 'pillow' is installed (pip install pillow).")

if __name__ == "__main__":
    run_simulation()

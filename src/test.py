import numpy as np
from solvers import CPMILPSolver

def run_test(name, starts, goals, obstacles, horizon, expected_feasible=True):
    print(f"--- Running Test: {name} ---")
    try:
        solver = CPMILPSolver(starts, goals, obstacles, horizon)
        x, u, beta, runtime, obj, gap = solver.solve()
        
        if expected_feasible:
            if x is not None:
                print(f"Result: SUCCESS (Feasible as expected). Obj: {obj:.4f}")
                return True
            else:
                print("Result: FAILED (Expected feasible, but got unfeasible)")
                return False
        else:
            if x is None:
                print("Result: SUCCESS (Unfeasible as expected)")
                return True
            else:
                print("Result: FAILED (Expected unfeasible, but got feasible)")
                return False
    except Exception as e:
        if not expected_feasible:
            print(f"Result: SUCCESS (Caught expected error: {e})")
            return True
        else:
            print(f"Result: ERROR (Unexpected crash): {e}")
            return False

# ==========================================
# 1. Simple Inputs (4 cases)
# ==========================================
def test_simple_inputs():
    print("\n>>> Category: Simple Inputs")
    results = []
    
    # CASE 1: Single agent, direct path
    results.append(run_test("Single Agent Direct", [[0,0]], [[5,5]], [], 20))
    
    # CASE 2: Two agents, parallel non-colliding paths
    results.append(run_test("Two Agents Parallel", [[0,0], [0,2]], [[5,0], [5,2]], [], 20))
    
    # CASE 3: Single agent dodging a small obstacle
    # Obstacle is between (4, -1) and (6, 1)
    results.append(run_test("Single Agent Dodge", [[0,0]], [[10,0]], [[4, 6, -1, 1]], 30))
    
    # CASE 4: Agent already at goal
    results.append(run_test("Stay at Goal", [[2,2]], [[2,2]], [], 5))
    
    return all(results)

# ==========================================
# 2. Boundary Conditions (4 cases)
# ==========================================
def test_boundary_conditions():
    print("\n>>> Category: Boundary Conditions")
    results = []
    
    # CASE 5: Tight horizon (Distance 5, Speed 0.5, T=10)
    results.append(run_test("Tight Horizon", [[0,0]], [[5,0]], [], 10))
    
    # CASE 6: Start/Goal very close to obstacle edge (r=0.25)
    # Obstacle x: [1.3, 2.0], Agent starts at (1, 1). Distance to edge is 0.3.
    results.append(run_test("Obstacle Edge", [[1,1]], [[3,1]], [[1.3, 2.0, 0, 2]], 20))
    
    # CASE 7: Many agents (4 agents crossing)
    starts = [[0,0], [10,10], [0,10], [10,0]]
    goals = [[10,10], [0,0], [10,0], [0,10]]
    results.append(run_test("4-Agent Cross", starts, goals, [], 40))
    
    # CASE 8: Large coordinates / Large BigM test
    results.append(run_test("Large Map", [[0,0]], [[100,100]], [], 300))
    
    return all(results)

# ==========================================
# 3. Nonsense (Invalid/Edge cases) (4 cases)
# ==========================================
def test_nonsense():
    print("\n>>> Category: Nonsense")
    results = []
    
    # CASE 9: Goal inside an obstacle (Unfeasible)
    # Obstacle box: [4, 6, 4, 6], Goal: (5, 5)
    results.append(run_test("Goal in Obstacle", [[0,0]], [[5,5]], [[4, 6, 4, 6]], 20, False))
    
    # CASE 10: Horizon too short for distance (Unfeasible)
    # dist=10, speed=0.5, max_dist=2.5. T=5.
    results.append(run_test("Short Horizon", [[0,0]], [[10,0]], [], 5, False))
    
    # CASE 11: Mismatched dimensions (Invalid Input)
    # Should handle 2 starts vs 1 goal gracefully (or fail)
    results.append(run_test("Mismatched Input", [[0,0], [1,1]], [[5,5]], [], 20, False))
    
    # CASE 12: Start inside obstacle (Unfeasible)
    results.append(run_test("Start in Obstacle", [[5,5]], [[10,10]], [[4, 6, 4, 6]], 20, False))
    
    return all(results)

if __name__ == "__main__":
    s1 = test_simple_inputs()
    s2 = test_boundary_conditions()
    s3 = test_nonsense()
    
    print("\n" + "="*30)
    print(f"Simple Inputs: {'PASS' if s1 else 'FAIL'}")
    print(f"Boundary Conditions: {'PASS' if s2 else 'FAIL'}")
    print(f"Nonsense: {'PASS' if s3 else 'FAIL'}")
    print("="*30)


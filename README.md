# README.md

## Overview

This project implements the two MIP formulations from the paper ["CP-MILP: Mixed Integer Linear Programming for Multi-Agent
Motion Planning with Linear Dynamics" by Zhongqiang Ren et al. (2025)](https://rap-lab.github.io/documents/publications/2025_RAL_CP_MILP.pdf) for solving the problem using Python and Gurobi.

## Requirements

- Gurobi Optimizer with license
- Dependencies: numpy, matplotlib, gurobipy, pillow(for GIF generation)

## Files

- `src/solvers.py`: Functions for two formulations and helper functions
- `src/example.py`: Test case and visualization
- `src/test.py`: Test cases for correctness verification
- `visualization/demo.gif`: Example output GIF
- `visualization/cp_milp_animation.gif`: New output GIF will be saved as this file

## Running

Run the example:

```bash
python src/example.py
```

## Output

- Printed results: Prints Gurobi's solving process, objective value, running time and the gap.
- GIF: Animation of agent paths in `visualization/cp_milp_animation.gif`

## gif Example

![demo](visualization/demo.gif)
The demo shows the path planning result for 6 agents .

## Testing

Use `src/test.py` to verify the correctness of the MILP formulation. The test suite is organized into three categories:

### Test Categories

- **Simple Inputs**: Basic valid scenarios including:
  - Single agent direct path
  - Two agents in parallel non-colliding paths
  - Single agent dodging a small obstacle
  - Agent already at goal position

- **Boundary Conditions**: Edge cases and corner scenarios:
  - Tight horizons requiring maximum speed
  - Start/Goal points close to obstacle edges
  - Multi-agent (4 agents) crossing scenarios
  - Large coordinate systems and Big-M stability

- **Nonsense (Infeasible/Edge Cases)**: Verification of failure handling:
  - Goal point located inside an obstacle
  - Horizon too short for the required distance
  - Mismatched input dimensions (e.g., agent/goal count mismatch)
  - Start point located inside an obstacle

### Running Tests

To run the verification suite, execute:

```bash
python src/test.py
```

### Example Test Output

```text
>>> Category: Simple Inputs
--- Running Test: Single Agent Direct ---
Result: SUCCESS ...
...
==============================
Simple Inputs: PASS
Boundary Conditions: PASS
Nonsense: PASS
==============================
```

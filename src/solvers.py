import gurobipy as gp
from gurobipy import GRB
import numpy as np

def get_linear_dynamics(dt=1.0):
    #Single Integrator
    A = np.eye(2)
    B = np.eye(2) * dt
    return A, B

class BaselineSolver:
    def __init__(self, starts, goals, obstacles, horizon, BigM=100, w1 = 0.5, w2 = 0.5, u_max= 0.5):
        self.starts = np.array(starts)
        self.goals = np.array(goals)
        self.num_agents = len(starts)
        self.obstacles = obstacles
        self.T = horizon
        self.M = BigM
        self.A, self.B = get_linear_dynamics(dt=1.0)
        self.nx = 2
        self.nu = 2
        self.w1 = w1
        self.w2 = w2
        self.u_max = u_max

    def solve(self):
        model = gp.Model("Baseline_MultiAgent_MILP")
        model.Params.OutputFlag = 1
        model.Params.MIPGap = 0.05

        x = model.addMVar((self.num_agents, self.T + 1, self.nx), lb=-float('inf'), name="x")
        u = model.addMVar((self.num_agents, self.T, self.nu), lb=-self.u_max, ub=self.u_max, name="u")
        b = model.addMVar((self.num_agents, self.T + 1), vtype=GRB.BINARY, name="b")

        for i in range(self.num_agents):
            model.addConstr(x[i, 0] == self.starts[i])
            model.addConstr(b[i, :].sum() == 1)

        for i in range(self.num_agents):
            for t in range(self.T):
                model.addConstr(x[i, t+1] == self.A @ x[i, t] + self.B @ u[i, t])

            for t in range(self.T + 1):
                model.addConstr(x[i, t] <= self.goals[i] + self.M * (1 - b[i, t]))
                model.addConstr(x[i, t] >= self.goals[i] - self.M * (1 - b[i, t]))

            r = 0.25 
            for t in range(self.T + 1):
                has_arrived = sum(b[i, j] for j in range(t+1))
                for obs in self.obstacles:
                    h = model.addMVar(4, vtype=GRB.BINARY)
                    model.addConstr(h.sum() >= 1)
                    model.addConstr(x[i, t, 0] <= obs[0] - r + self.M * (1 - h[0]) + self.M * has_arrived)
                    model.addConstr(x[i, t, 0] >= obs[1] + r - self.M * (1 - h[1]) - self.M * has_arrived)
                    model.addConstr(x[i, t, 1] <= obs[2] - r + self.M * (1 - h[2]) + self.M * has_arrived)
                    model.addConstr(x[i, t, 1] >= obs[3] + r - self.M * (1 - h[3]) - self.M * has_arrived)

        d_min = 0.6
        for t in range(self.T + 1):
            for i in range(self.num_agents):
                for j in range(i + 1, self.num_agents):
                    h_ij = model.addMVar(4, vtype=GRB.BINARY)
                    model.addConstr(h_ij.sum() >= 1)
                    relax = sum(b[i, k] for k in range(t+1)) + sum(b[j, k] for k in range(t+1))
                    model.addConstr(x[i, t, 0] - x[j, t, 0] <= -d_min + self.M * (1 - h_ij[0]))
                    model.addConstr(x[i, t, 0] - x[j, t, 0] >= d_min - self.M * (1 - h_ij[1]))
                    model.addConstr(x[i, t, 1] - x[j, t, 1] <= -d_min + self.M * (1 - h_ij[2]))
                    model.addConstr(x[i, t, 1] - x[j, t, 1] >= d_min - self.M * (1 - h_ij[3]))


        abs_u = model.addMVar((self.num_agents, self.T, self.nu), lb=0.0, name="abs_u")
        obj = 0
        for i in range(self.num_agents):
            for t in range(self.T):
                for n in range(self.nu):
                    model.addConstr(abs_u[i, t, n] >= u[i, t, n])
                    model.addConstr(abs_u[i, t, n] >= -u[i, t, n])
                obj += self.w1 * (t+1) * b[i, t+1]
        obj += self.w2 * abs_u.sum()
        model.setObjective(obj, GRB.MINIMIZE)

        model.optimize()

        if model.Status == GRB.OPTIMAL:
            gap = (model.ObjBound - model.ObjVal) / abs(model.ObjVal) * 100 if abs(model.ObjVal) > 1e-6 else 0
            return x.X, u.X, model.Runtime, model.ObjVal, gap
        else:
            return None, None, None, None, None

class CPMILPSolver:
    def __init__(self, starts, goals, obstacles, horizon, bigM = 100,w1 = 0.5, w2 = 0.5, u_max= 0.5):
        self.starts = np.array(starts)
        self.goals = np.array(goals)
        self.num_agents = len(starts)
        self.obstacles = obstacles
        self.T = horizon
        self.A, self.B = get_linear_dynamics(dt=1.0)
        self.nx = 2
        self.nu = 2
        self.w1 = w1
        self.w2 = w2
        self.u_max = u_max
        self.M = bigM

    def solve(self):
        model = gp.Model("CP_MultiAgent_MILP")
        model.Params.OutputFlag = 1
        model.Params.MIPGap = 0.05

        x = model.addMVar((self.num_agents, self.T + 1, self.nx), lb=-float('inf'), name="x")
        v = model.addMVar((self.num_agents, self.T, self.nu), lb=-float('inf'), name="v")
        beta = model.addMVar((self.num_agents, self.T + 1), vtype=GRB.BINARY, name="beta")

        for i in range(self.num_agents):
            model.addConstr(x[i, 0] == self.starts[i])
            model.addConstr(beta[i, 0] == 1)

        u_max = self.u_max
        r = 0.25

        for i in range(self.num_agents):
            for t in range(self.T):
                model.addConstr(beta[i, t] >= beta[i, t+1])

            for t in range(self.T):
                model.addConstr(x[i, t+1] == self.A @ x[i, t] + self.B @ v[i, t])
                model.addConstr(v[i, t] <= u_max * beta[i, t])
                model.addConstr(v[i, t] >= -u_max * beta[i, t])

            model.addConstr(x[i, self.T] == self.goals[i])
            for t in range(self.T + 1):
                for obs in self.obstacles:
                    h = model.addMVar(4, vtype=GRB.BINARY)
                    model.addConstr(h.sum() >= 1)
                    model.addConstr(x[i, t, 0] <= obs[0] - r + self.M * (1 - h[0]))
                    model.addConstr(x[i, t, 0] >= obs[1] + r - self.M * (1 - h[1]))
                    model.addConstr(x[i, t, 1] <= obs[2] - r + self.M * (1 - h[2]))
                    model.addConstr(x[i, t, 1] >= obs[3] + r - self.M * (1 - h[3]))

        d_min = 0.6
        for t in range(self.T + 1):
            for i in range(self.num_agents):
                for j in range(i + 1, self.num_agents):
                    h_ij = model.addMVar(4, vtype=GRB.BINARY)
                    model.addConstr(h_ij.sum() >= 1)
                    model.addConstr(x[i, t, 0] - x[j, t, 0] <= -d_min + self.M * (1 - h_ij[0]))
                    model.addConstr(x[i, t, 0] - x[j, t, 0] >= d_min - self.M * (1 - h_ij[1]))
                    model.addConstr(x[i, t, 1] - x[j, t, 1] <= -d_min + self.M * (1 - h_ij[2]))
                    model.addConstr(x[i, t, 1] - x[j, t, 1] >= d_min - self.M * (1 - h_ij[3]))

        abs_v = model.addMVar((self.num_agents, self.T, self.nu), lb=0.0, name="abs_v")
        for i in range(self.num_agents):
            for t in range(self.T):
                for n in range(self.nu):
                    model.addConstr(abs_v[i, t, n] >= v[i, t, n])
                    model.addConstr(abs_v[i, t, n] >= -v[i, t, n])
        obj = self.w1 * beta.sum() + self.w2 * abs_v.sum()
        model.setObjective(obj, GRB.MINIMIZE)


        model.optimize()

        if model.Status == GRB.OPTIMAL:
            gap = (model.ObjBound - model.ObjVal) / abs(model.ObjVal) * 100 if abs(model.ObjVal) > 1e-6 else 0
            return x.X, v.X, beta.X, model.Runtime, model.ObjVal, gap
        else:
            return None, None, None, None, None, None


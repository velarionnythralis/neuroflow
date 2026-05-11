# NeuroFlow

NeuroFlow is a discrete-event simulator for routing in stochastic networks. It compares
Q-learning routing against classic shortest-path and distance-vector baselines in a
queueing network with M/M/1 service.

## What it does
- Models packet arrivals as a Poisson process or Pareto heavy-tail (per flow class).
- Supports exponential or deterministic service times (M/M/1 or M/D/1).
- Supports directed graph topologies (grid and fishnet).
- Trains a distributed Q-learning router with state aggregation.
- Offers a DQN router with neighbor-aware state for large spaces.
- Produces a plot of average latency W vs utilization rho.

## Quick start

1) Create a virtualenv and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2) Run a grid experiment:

```bash
python run_experiment.py --topology grid --grid-width 4 --grid-height 4 \
  --arrival-rates 0.2,0.4,0.6,0.8 --max-packets 5000 --warmup-packets 500
```

3) Run a fishnet experiment:

```bash
python run_experiment.py --topology fishnet --arrival-rates 0.2,0.4,0.6,0.8
```

4) Override flows (format: `src:dst[:weight[:type]]`, default type A):

```bash
python run_experiment.py --topology fishnet --flows "S1:A:1:A,S1:B:1:B,S2:B:1:A,S2:D:1:B"
```

5) Use Pareto heavy-tail arrivals:

```bash
python run_experiment.py --topology fishnet --arrival-dist pareto --pareto-alpha 2.5
```

6) Use deterministic service times:

```bash
python run_experiment.py --topology fishnet --service-dist deterministic
```

7) Customize flow class alphas (default A:3.0,B:1.5):

```bash
python run_experiment.py --topology fishnet --arrival-dist pareto --flow-class-alphas "A:3.0,B:1.5"
```

8) Run the DQN agent (requires PyTorch):

```bash
pip install torch
python run_experiment.py --topology fishnet --agents dqn --arrival-dist pareto
```

The script writes `latency_vs_rho.png` in the repo root.

## Notes
- Utilization is computed as rho = lambda / (mu * number_of_nodes).
- The Q-learning reward uses the next-node queue length as instantaneous cost.
- State is (current node, destination, flow type, local queue bin, neighbor queue bins).
- For finite buffers, set `max_queue` in `SimConfig`.

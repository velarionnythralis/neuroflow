from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class Flow:
    source: str
    dest: str
    weight: float = 1.0
    flow_type: str = "A"


@dataclass
class SimConfig:
    seed: int = 7
    mu: float = 1.0
    service_dist: str = "exponential"
    arrival_rate: float = 0.5
    arrival_dist: str = "exponential"
    pareto_alpha: float = 2.5
    flow_class_alphas: Dict[str, float] = field(
        default_factory=lambda: {"A": 3.0, "B": 1.5}
    )
    default_flow_type: str = "A"
    max_packets: int = 5000
    warmup_packets: int = 500
    queue_bins: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 8, 13, 21)
    epsilon: float = 0.1
    alpha: float = 0.2
    gamma: float = 0.9
    queue_weight: float = 1.0
    topology: str = "grid"
    grid_width: int = 4
    grid_height: int = 4
    edge_weight: float = 1.0
    edge_jitter: float = 0.2
    max_queue: Optional[int] = None
    drop_penalty: float = 10.0
    neighbor_pad_value: int = -1
    dqn_hidden_sizes: Tuple[int, ...] = (64, 64)
    dqn_lr: float = 1e-3
    dqn_batch: int = 64
    dqn_buffer: int = 10000
    dqn_target_update: int = 200
    dqn_min_buffer: int = 200
    flows: List[Flow] = field(default_factory=list)


@dataclass
class ExperimentConfig:
    arrival_rates: List[float] = field(
        default_factory=lambda: [0.2, 0.4, 0.6, 0.8]
    )
    repeats: int = 3
    plot_path: str = "latency_vs_rho.png"

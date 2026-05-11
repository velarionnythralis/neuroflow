import argparse
import csv
import random
from dataclasses import replace
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt

from neuroflow.agents import DQNRouter, DijkstraRouter, DistanceVectorRouter, QLearningRouter
from neuroflow.config import ExperimentConfig, Flow, SimConfig
from neuroflow.sim import DiscreteEventSimulator
from neuroflow.topology import make_fishnet, make_grid


def build_graph(config: SimConfig):
    if config.topology == "grid":
        return make_grid(
            width=config.grid_width,
            height=config.grid_height,
            weight=config.edge_weight,
            jitter=config.edge_jitter,
            seed=config.seed,
        )
    if config.topology == "fishnet":
        return make_fishnet()
    raise ValueError(f"unknown topology {config.topology}")


def parse_rates(value: str) -> List[float]:
    return [float(item) for item in value.split(",") if item]


def parse_flows(value: str) -> List[Flow]:
    if not value:
        return []
    flows = []
    for item in value.split(","):
        parts = item.split(":")
        if len(parts) == 2:
            source, dest = parts
            weight = 1.0
            flow_type = "A"
        elif len(parts) == 3:
            source, dest, third = parts
            try:
                weight = float(third)
                flow_type = "A"
            except ValueError:
                weight = 1.0
                flow_type = third
        elif len(parts) == 4:
            source, dest, weight_raw, flow_type = parts
            weight = float(weight_raw)
        else:
            raise ValueError(
                f"invalid flow '{item}', use src:dst[:weight[:type]]"
            )
        flows.append(
            Flow(source=source, dest=dest, weight=weight, flow_type=flow_type)
        )
    return flows


def parse_agents(value: str) -> List[str]:
    agents = [item.strip() for item in value.split(",") if item.strip()]
    if not agents:
        return []
    if "all" in agents:
        return ["q_learning", "dqn", "dijkstra", "distance-vector"]
    return agents


def parse_flow_class_alphas(value: str) -> Dict[str, float]:
    if not value:
        return {}
    pairs = [item.strip() for item in value.split(",") if item.strip()]
    alphas: Dict[str, float] = {}
    for pair in pairs:
        parts = pair.split(":")
        if len(parts) != 2:
            raise ValueError(f"invalid flow class '{pair}', use type:alpha")
        flow_type, alpha_raw = parts
        alphas[flow_type] = float(alpha_raw)
    return alphas


def default_flows(config: SimConfig) -> List[Flow]:
    if config.topology == "fishnet":
        return [
            Flow("S1", "A", 1.0, "A"),
            Flow("S1", "B", 1.0, "B"),
            Flow("S2", "B", 1.0, "A"),
            Flow("S2", "D", 1.0, "B"),
        ]
    if config.topology == "grid":
        src_left = "n0_0"
        src_right = f"n0_{config.grid_width - 1}"
        dst_left = f"n{config.grid_height - 1}_0"
        dst_right = f"n{config.grid_height - 1}_{config.grid_width - 1}"
        return [
            Flow(src_left, dst_right, 1.0, "A"),
            Flow(src_left, dst_left, 0.8, "B"),
            Flow(src_right, dst_right, 0.8, "A"),
            Flow(src_right, dst_left, 1.0, "B"),
        ]
    return []


def validate_flows(
    flows: List[Flow], nodes: List[str], flow_class_alphas: Dict[str, float]
) -> None:
    node_set = set(nodes)
    for flow in flows:
        if flow.source not in node_set:
            raise ValueError(f"flow source {flow.source} not in graph")
        if flow.dest not in node_set:
            raise ValueError(f"flow dest {flow.dest} not in graph")
        if flow.source == flow.dest:
            raise ValueError(f"flow {flow.source}->{flow.dest} must differ")
        if flow.flow_type not in flow_class_alphas:
            raise ValueError(
                f"flow type {flow.flow_type} missing from flow class alphas"
            )


def format_flows(flows: List[Flow]) -> str:
    return ",".join(
        f"{flow.source}:{flow.dest}:{flow.weight}:{flow.flow_type}" for flow in flows
    )


def run_policy(
    router_factory,
    graph,
    sim_config: SimConfig,
    arrival_rates: List[float],
    repeats: int,
    seed: int,
) -> Tuple[List[float], List[float]]:
    means = []
    stds = []
    for rate in arrival_rates:
        samples = []
        for rep in range(repeats):
            rng = random.Random(seed + rep)
            run_cfg = replace(sim_config, arrival_rate=rate)
            router = router_factory(graph, run_cfg, rng)
            sim = DiscreteEventSimulator(graph, router, run_cfg, rng)
            result = sim.run()
            samples.append(result.avg_latency)
        means.append(float(np.mean(samples)))
        stds.append(float(np.std(samples)))
    return means, stds


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroFlow routing simulation")
    parser.add_argument("--topology", choices=["grid", "fishnet"], default="grid")
    parser.add_argument("--grid-width", type=int, default=4)
    parser.add_argument("--grid-height", type=int, default=4)
    parser.add_argument("--mu", type=float, default=1.0)
    parser.add_argument(
        "--service-dist",
        choices=["exponential", "deterministic"],
        default="exponential",
    )
    parser.add_argument(
        "--arrival-rates",
        type=parse_rates,
        default=parse_rates("0.2,0.4,0.6,0.8"),
    )
    parser.add_argument("--arrival-dist", choices=["exponential", "pareto"], default="exponential")
    parser.add_argument("--pareto-alpha", type=float, default=2.5)
    parser.add_argument("--flow-class-alphas", default="A:3.0,B:1.5")
    parser.add_argument("--flows", default="")
    parser.add_argument("--agents", default="q_learning,dijkstra,distance-vector")
    parser.add_argument("--max-packets", type=int, default=5000)
    parser.add_argument("--warmup-packets", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--queue-weight", type=float, default=1.0)
    parser.add_argument("--dqn-hidden", default="64,64")
    parser.add_argument("--dqn-lr", type=float, default=1e-3)
    parser.add_argument("--dqn-batch", type=int, default=64)
    parser.add_argument("--dqn-buffer", type=int, default=10000)
    parser.add_argument("--dqn-target-update", type=int, default=200)
    parser.add_argument("--dqn-min-buffer", type=int, default=200)
    parser.add_argument("--plot", default="latency_vs_rho.png")
    parser.add_argument("--summary", default="")
    parser.add_argument("--seed", type=int, default=7)

    args = parser.parse_args()

    if any(rate >= args.mu for rate in args.arrival_rates):
        raise ValueError("arrival rates must be < mu for stability")
    if args.arrival_dist == "pareto" and args.pareto_alpha <= 1.0:
        raise ValueError("pareto alpha must be > 1 for finite mean")

    hidden_sizes = tuple(int(item) for item in args.dqn_hidden.split(",") if item)
    agent_list = parse_agents(args.agents)
    flow_class_alphas = parse_flow_class_alphas(args.flow_class_alphas)
    if args.arrival_dist == "pareto":
        for flow_type, alpha in flow_class_alphas.items():
            if alpha <= 1.0:
                raise ValueError(
                    f"flow class {flow_type} alpha must be > 1 for finite mean"
                )

    sim_config = SimConfig(
        seed=args.seed,
        mu=args.mu,
        service_dist=args.service_dist,
        arrival_rate=0.0,
        arrival_dist=args.arrival_dist,
        pareto_alpha=args.pareto_alpha,
        flow_class_alphas=flow_class_alphas,
        max_packets=args.max_packets,
        warmup_packets=args.warmup_packets,
        epsilon=args.epsilon,
        alpha=args.alpha,
        gamma=args.gamma,
        queue_weight=args.queue_weight,
        topology=args.topology,
        grid_width=args.grid_width,
        grid_height=args.grid_height,
        dqn_hidden_sizes=hidden_sizes,
        dqn_lr=args.dqn_lr,
        dqn_batch=args.dqn_batch,
        dqn_buffer=args.dqn_buffer,
        dqn_target_update=args.dqn_target_update,
        dqn_min_buffer=args.dqn_min_buffer,
    )
    exp_config = ExperimentConfig(
        arrival_rates=args.arrival_rates, repeats=args.repeats, plot_path=args.plot
    )

    graph = build_graph(sim_config)
    flows = parse_flows(args.flows) if args.flows else default_flows(sim_config)
    if not flows:
        raise ValueError("no flows specified; pass --flows or use a known topology")
    validate_flows(flows, graph.nodes, sim_config.flow_class_alphas)
    sim_config = replace(sim_config, flows=flows)

    policies = {
        "q_learning": ("Q-Learning", lambda g, cfg, rng: QLearningRouter(cfg.alpha, cfg.gamma, cfg.epsilon)),
        "dijkstra": ("Dijkstra", lambda g, cfg, rng: DijkstraRouter(g)),
        "distance-vector": (
            "Distance-Vector",
            lambda g, cfg, rng: DistanceVectorRouter(cfg.queue_weight),
        ),
        "dqn": ("DQN", lambda g, cfg, rng: DQNRouter(g, cfg, rng)),
    }

    selected = {}
    for agent in agent_list:
        if agent not in policies:
            raise ValueError(f"unknown agent '{agent}'")
        label, factory = policies[agent]
        selected[label] = factory

    results: Dict[str, Tuple[List[float], List[float]]] = {}
    for label, factory in selected.items():
        means, stds = run_policy(
            factory,
            graph,
            sim_config,
            exp_config.arrival_rates,
            exp_config.repeats,
            sim_config.seed,
        )
        results[label] = (means, stds)

    rhos = [
        rate / (sim_config.mu * len(graph.nodes)) for rate in exp_config.arrival_rates
    ]

    if args.summary:
        flow_desc = format_flows(flows)
        with open(args.summary, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "agent",
                    "arrival_rate",
                    "rho",
                    "mean_latency",
                    "std_latency",
                    "repeats",
                    "max_packets",
                    "warmup_packets",
                    "topology",
                    "arrival_dist",
                    "service_dist",
                    "pareto_alpha",
                    "flow_class_alphas",
                    "flows",
                ]
            )
            for name, (means, stds) in results.items():
                for rate, rho, mean, std in zip(
                    exp_config.arrival_rates, rhos, means, stds
                ):
                    writer.writerow(
                        [
                            name,
                            rate,
                            rho,
                            mean,
                            std,
                            exp_config.repeats,
                            sim_config.max_packets,
                            sim_config.warmup_packets,
                            sim_config.topology,
                            sim_config.arrival_dist,
                            sim_config.service_dist,
                            sim_config.pareto_alpha,
                            args.flow_class_alphas,
                            flow_desc,
                        ]
                    )
        print(f"saved summary to {args.summary}")

    plt.figure(figsize=(8, 5))
    for name, (means, stds) in results.items():
        plt.errorbar(rhos, means, yerr=stds, marker="o", capsize=3, label=name)
    plt.xlabel("Utilization (rho)")
    plt.ylabel("Average Latency W")
    plt.title("Latency vs Utilization")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(exp_config.plot_path)
    print(f"saved plot to {exp_config.plot_path}")


if __name__ == "__main__":
    main()

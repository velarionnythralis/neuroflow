from collections import deque
from dataclasses import dataclass
import heapq
import random
from typing import Deque, Dict, List, Optional, Tuple

from .agents import BaseRouter
from .config import Flow, SimConfig
from .topology import Graph


@dataclass(order=True)
class Event:
    time: float
    seq: int
    kind: str
    node: Optional[str] = None
    packet: Optional["Packet"] = None
    flow_id: Optional[int] = None


@dataclass
class Packet:
    packet_id: int
    source: str
    dest: str
    flow_type: str
    created_time: float
    prev_state: Optional[Tuple] = None
    prev_action: Optional[str] = None
    next_hop: Optional[str] = None


class Node:
    def __init__(self, node_id: str, mu: float, max_queue: Optional[int]) -> None:
        self.node_id = node_id
        self.mu = mu
        self.max_queue = max_queue
        self.queue: Deque[Packet] = deque()
        self.busy = False

    def system_size(self) -> int:
        return len(self.queue) + (1 if self.busy else 0)

    def can_accept(self) -> bool:
        if self.max_queue is None:
            return True
        return self.system_size() < self.max_queue


@dataclass
class SimulationResult:
    avg_latency: float
    latencies: List[float]
    delivered: int
    dropped: int
    offered_load: float


def queue_bin(level: int, bins: Tuple[int, ...]) -> int:
    for idx, threshold in enumerate(bins):
        if level <= threshold:
            return idx
    return len(bins)


class DiscreteEventSimulator:
    def __init__(
        self,
        graph: Graph,
        router: BaseRouter,
        config: SimConfig,
        rng: random.Random,
    ) -> None:
        self.graph = graph
        self.router = router
        self.config = config
        self.rng = rng
        self.nodes: Dict[str, Node] = {
            node: Node(node, config.mu, config.max_queue) for node in graph.nodes
        }
        self.neighbor_order = {
            node: sorted(neighbor for neighbor, _ in graph.neighbors(node))
            for node in graph.nodes
        }
        self.max_degree = max((len(neighbors) for neighbors in self.neighbor_order.values()), default=0)
        self.event_queue: List[Event] = []
        self.event_seq = 0
        self.time = 0.0
        self.packet_id = 0
        self.delivered = 0
        self.dropped = 0
        self.latencies: List[float] = []
        self.flow_rates = self._build_flow_rates(config.flows)

    def _flow_alpha(self, flow_type: str) -> float:
        return self.config.flow_class_alphas.get(flow_type, self.config.pareto_alpha)

    def _build_flow_rates(
        self, flows: List[Flow]
    ) -> List[Tuple[str, str, float, str, float]]:
        if not flows:
            return []
        total_weight = sum(flow.weight for flow in flows)
        if total_weight <= 0 or self.config.arrival_rate <= 0:
            return [
                (flow.source, flow.dest, 0.0, flow.flow_type, self._flow_alpha(flow.flow_type))
                for flow in flows
            ]
        scale = self.config.arrival_rate / total_weight
        return [
            (
                flow.source,
                flow.dest,
                flow.weight * scale,
                flow.flow_type,
                self._flow_alpha(flow.flow_type),
            )
            for flow in flows
        ]

    def _schedule(
        self,
        time: float,
        kind: str,
        node: Optional[str],
        packet: Optional[Packet],
        flow_id: Optional[int] = None,
    ) -> None:
        heapq.heappush(
            self.event_queue,
            Event(
                time=time,
                seq=self.event_seq,
                kind=kind,
                node=node,
                packet=packet,
                flow_id=flow_id,
            ),
        )
        self.event_seq += 1

    def _node_loads(self) -> Dict[str, int]:
        return {node_id: node.system_size() for node_id, node in self.nodes.items()}

    def _neighbor_bins(self, node_id: str) -> Tuple[int, ...]:
        bins = []
        for neighbor in self.neighbor_order[node_id]:
            bins.append(queue_bin(self.nodes[neighbor].system_size(), self.config.queue_bins))
        while len(bins) < self.max_degree:
            bins.append(self.config.neighbor_pad_value)
        return tuple(bins)

    def _state(self, node_id: str, dest: str, flow_type: str, load: int) -> Tuple:
        return (
            node_id,
            dest,
            flow_type,
            queue_bin(load, self.config.queue_bins),
            self._neighbor_bins(node_id),
        )

    def _start_service(self, node: Node) -> None:
        if not node.queue:
            node.busy = False
            return
        packet = node.queue.popleft()
        node.busy = True
        if self.config.service_dist == "deterministic":
            service_time = 1.0 / node.mu
        else:
            service_time = self.rng.expovariate(node.mu)
        self._schedule(self.time + service_time, "departure", node.node_id, packet)

    def _record_latency(self, packet: Packet) -> None:
        latency = self.time - packet.created_time
        self.delivered += 1
        if self.delivered > self.config.warmup_packets:
            self.latencies.append(latency)

    def _sample_source_dest(self) -> Tuple[str, str]:
        source = self.rng.choice(self.graph.nodes)
        dest = self.rng.choice(self.graph.nodes)
        while dest == source:
            dest = self.rng.choice(self.graph.nodes)
        return source, dest

    def _sample_interarrival(
        self, rate: float, alpha: Optional[float] = None
    ) -> Optional[float]:
        if rate <= 0:
            return None
        if self.config.arrival_dist == "pareto":
            shape = alpha if alpha is not None else self.config.pareto_alpha
            xm = (shape - 1.0) / (shape * rate)
            return xm * self.rng.paretovariate(shape)
        return self.rng.expovariate(rate)

    def _handle_external_arrival(self, flow_id: Optional[int]) -> None:
        if flow_id is None or not self.flow_rates:
            source, dest = self._sample_source_dest()
            rate = self.config.arrival_rate
            flow_type = self.config.default_flow_type
            alpha = self._flow_alpha(flow_type)
        else:
            source, dest, rate, flow_type, alpha = self.flow_rates[flow_id]

        packet = Packet(
            packet_id=self.packet_id,
            source=source,
            dest=dest,
            flow_type=flow_type,
            created_time=self.time,
        )
        self.packet_id += 1
        self._schedule(self.time, "arrival", source, packet)
        interarrival = self._sample_interarrival(rate, alpha=alpha)
        if interarrival is not None:
            next_time = self.time + interarrival
            self._schedule(next_time, "external_arrival", None, None, flow_id)

    def _handle_arrival(self, node_id: str, packet: Packet) -> None:
        node = self.nodes[node_id]
        load = node.system_size()
        neighbors = self.graph.neighbors(node_id)
        terminal = node_id == packet.dest
        can_accept = node.can_accept()

        if packet.prev_state is not None:
            if terminal:
                self.router.observe_transition(
                    packet.prev_state,
                    packet.prev_action,
                    cost=load,
                    next_state=None,
                    next_actions=[],
                    terminal=True,
                )
            elif (not can_accept) or (not neighbors):
                self.router.observe_transition(
                    packet.prev_state,
                    packet.prev_action,
                    cost=load + self.config.drop_penalty,
                    next_state=None,
                    next_actions=[],
                    terminal=True,
                )
            else:
                next_state = self._state(node_id, packet.dest, packet.flow_type, load)
                next_actions = [neighbor for neighbor, _ in neighbors]
                self.router.observe_transition(
                    packet.prev_state,
                    packet.prev_action,
                    cost=load,
                    next_state=next_state,
                    next_actions=next_actions,
                    terminal=False,
                )

        if terminal:
            self._record_latency(packet)
            return

        if (not can_accept) or (not neighbors):
            self.dropped += 1
            return

        state = self._state(node_id, packet.dest, packet.flow_type, load)
        next_hop = self.router.select_next_hop(
            state=state,
            node=node_id,
            dest=packet.dest,
            neighbors=neighbors,
            graph=self.graph,
            rng=self.rng,
            node_loads=self._node_loads(),
        )
        packet.prev_state = state
        packet.prev_action = next_hop
        packet.next_hop = next_hop
        node.queue.append(packet)

        if not node.busy:
            self._start_service(node)

    def _handle_departure(self, node_id: str, packet: Packet) -> None:
        node = self.nodes[node_id]
        node.busy = False
        if node.queue:
            self._start_service(node)
        if packet.next_hop is None:
            self.dropped += 1
            return
        delay = self.graph.edge_weight(node_id, packet.next_hop)
        self._schedule(self.time + delay, "arrival", packet.next_hop, packet)

    def _seed_external_arrivals(self) -> None:
        if self.flow_rates:
            for idx, (_, _, rate, _, alpha) in enumerate(self.flow_rates):
                interarrival = self._sample_interarrival(rate, alpha=alpha)
                if interarrival is None:
                    continue
                first_time = self.time + interarrival
                self._schedule(first_time, "external_arrival", None, None, idx)
        else:
            alpha = self._flow_alpha(self.config.default_flow_type)
            interarrival = self._sample_interarrival(self.config.arrival_rate, alpha=alpha)
            if interarrival is None:
                return
            first_time = self.time + interarrival
            self._schedule(first_time, "external_arrival", None, None, None)

    def run(self) -> SimulationResult:
        self._seed_external_arrivals()
        target = self.config.max_packets + self.config.warmup_packets

        while self.delivered < target:
            if not self.event_queue:
                break
            event = heapq.heappop(self.event_queue)
            self.time = event.time
            if event.kind == "external_arrival":
                self._handle_external_arrival(event.flow_id)
            elif event.kind == "arrival":
                self._handle_arrival(event.node, event.packet)
            elif event.kind == "departure":
                self._handle_departure(event.node, event.packet)

        avg_latency = sum(self.latencies) / len(self.latencies) if self.latencies else 0.0
        offered_load = self.config.arrival_rate / (self.config.mu * len(self.graph.nodes))
        return SimulationResult(
            avg_latency=avg_latency,
            latencies=self.latencies,
            delivered=self.delivered,
            dropped=self.dropped,
            offered_load=offered_load,
        )

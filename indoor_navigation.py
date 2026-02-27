from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

GraphMap = Dict[str, Dict[str, object]]

CAMPUS_GRAPH: GraphMap = {
    "Main_Entry": {"x": 900, "y": 300, "neighbors": ["Admin_Block", "PG_Block", "Canteen"]},
    "Admin_Block": {"x": 700, "y": 350, "neighbors": ["Main_Entry", "Central_Block", "Library"]},
    "Central_Block": {"x": 600, "y": 300, "neighbors": ["Admin_Block", "ECE_Department", "ME_Department", "Civil_Block"]},
    "Library": {"x": 550, "y": 400, "neighbors": ["Admin_Block", "Sports_Block"]},
    "Sports_Block": {"x": 500, "y": 500, "neighbors": ["Library", "Sports_Ground"]},
    "Sports_Ground": {"x": 500, "y": 650, "neighbors": ["Sports_Block", "Park"]},
    "Park": {"x": 650, "y": 550, "neighbors": ["Sports_Ground", "Canteen"]},
    "Canteen": {"x": 800, "y": 400, "neighbors": ["Main_Entry", "Park", "PG_Block"]},
    "PG_Block": {"x": 850, "y": 250, "neighbors": ["Main_Entry", "Canteen", "Hostel_Zone"]},
    "Hostel_Zone": {"x": 900, "y": 150, "neighbors": ["PG_Block"]},
    "ECE_Department": {"x": 580, "y": 280, "neighbors": ["Central_Block"]},
    "ME_Department": {"x": 600, "y": 250, "neighbors": ["Central_Block"]},
    "Civil_Block": {"x": 620, "y": 320, "neighbors": ["Central_Block"]},
    "Forest_Area": {"x": 300, "y": 200, "neighbors": []},
    "Lake": {"x": 250, "y": 150, "neighbors": []},
}

HOME_GRAPH: GraphMap = {
    "Entrance": {"x": 100, "y": 200, "neighbors": ["Living_Room"]},
    "Living_Room": {"x": 200, "y": 200, "neighbors": ["Entrance", "Kitchen", "Bedroom", "Bathroom"]},
    "Kitchen": {"x": 200, "y": 100, "neighbors": ["Living_Room"]},
    "Bedroom": {"x": 300, "y": 200, "neighbors": ["Living_Room"]},
    "Bathroom": {"x": 200, "y": 300, "neighbors": ["Living_Room"]},
}


@dataclass
class RouteResult:
    path: List[str]
    total_distance: float
    instructions: List[str]


class IndoorNavigator:
    def __init__(self) -> None:
        self.graphs: Dict[str, GraphMap] = {
            "campus": CAMPUS_GRAPH,
            "home": HOME_GRAPH,
        }
        self.default_start: Dict[str, str] = {
            "campus": "Main_Entry",
            "home": "Entrance",
        }

    def set_graph(self, name: str, graph: GraphMap) -> None:
        self._validate_graph(name, graph)
        self.graphs[name] = graph

    def get_graph_nodes(self, name: str) -> List[str]:
        graph = self._get_graph(name)
        return sorted(graph.keys())

    def nearest_node(self, name: str, x: float, y: float) -> str:
        graph = self._get_graph(name)
        best_node = ""
        best_distance = float("inf")
        for node, data in graph.items():
            nx = float(data["x"])
            ny = float(data["y"])
            d = math.hypot(nx - x, ny - y)
            if d < best_distance:
                best_distance = d
                best_node = node
        if not best_node:
            raise ValueError(f"No nodes available in graph '{name}'.")
        return best_node

    def route(self, name: str, start: str, goal: str) -> RouteResult:
        graph = self._get_graph(name)
        if start not in graph:
            raise ValueError(f"Start node '{start}' does not exist in graph '{name}'.")
        if goal not in graph:
            raise ValueError(f"Goal node '{goal}' does not exist in graph '{name}'.")

        pq: List[Tuple[float, str]] = [(0.0, start)]
        dist: Dict[str, float] = {start: 0.0}
        prev: Dict[str, str] = {}

        while pq:
            current_dist, node = heapq.heappop(pq)
            if node == goal:
                break
            if current_dist > dist.get(node, float("inf")):
                continue

            neighbors = graph[node].get("neighbors", [])
            for neighbor in neighbors:
                if neighbor not in graph:
                    continue
                edge_cost = self._distance(graph, node, neighbor)
                nd = current_dist + edge_cost
                if nd < dist.get(neighbor, float("inf")):
                    dist[neighbor] = nd
                    prev[neighbor] = node
                    heapq.heappush(pq, (nd, neighbor))

        if goal not in dist:
            raise ValueError(f"No route found from '{start}' to '{goal}' in graph '{name}'.")

        path = self._reconstruct_path(prev, start, goal)
        total_distance = dist[goal]
        return RouteResult(
            path=path,
            total_distance=round(total_distance, 2),
            instructions=self._to_instructions(path),
        )

    def route_to_destination(
        self, name: str, goal: str, start: str | None = None
    ) -> RouteResult:
        graph = self._get_graph(name)
        chosen_start = start or self.default_start.get(name)
        if chosen_start is None:
            # Fallback to first node if default start wasn't configured.
            chosen_start = next(iter(graph.keys()))
        return self.route(name, chosen_start, goal)

    def _get_graph(self, name: str) -> GraphMap:
        if name not in self.graphs:
            raise ValueError(f"Unknown graph '{name}'.")
        return self.graphs[name]

    def _validate_graph(self, name: str, graph: GraphMap) -> None:
        if not isinstance(graph, dict) or not graph:
            raise ValueError(f"Graph '{name}' must be a non-empty object.")

        for node, data in graph.items():
            if not isinstance(data, dict):
                raise ValueError(f"Node '{node}' must map to an object.")
            if "x" not in data or "y" not in data or "neighbors" not in data:
                raise ValueError(f"Node '{node}' must contain x, y, and neighbors.")
            if not isinstance(data["neighbors"], list):
                raise ValueError(f"Node '{node}' neighbors must be a list.")

        for node, data in graph.items():
            for neighbor in data["neighbors"]:
                if neighbor not in graph:
                    raise ValueError(
                        f"Node '{node}' references missing neighbor '{neighbor}'."
                    )

    def _distance(self, graph: GraphMap, n1: str, n2: str) -> float:
        p1 = graph[n1]
        p2 = graph[n2]
        return math.hypot(float(p1["x"]) - float(p2["x"]), float(p1["y"]) - float(p2["y"]))

    def _reconstruct_path(self, prev: Dict[str, str], start: str, goal: str) -> List[str]:
        node = goal
        path = [node]
        while node != start:
            node = prev[node]
            path.append(node)
        path.reverse()
        return path

    def _to_instructions(self, path: List[str]) -> List[str]:
        if len(path) <= 1:
            return ["You are already at the destination."]

        steps: List[str] = []
        for i in range(len(path) - 1):
            src = path[i]
            dst = path[i + 1]
            steps.append(f"Move from {src} to {dst}.")
        steps.append(f"Arrived at {path[-1]}.")
        return steps

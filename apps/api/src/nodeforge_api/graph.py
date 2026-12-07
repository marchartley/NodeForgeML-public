"""Structural graph validation; evaluation and normalization are user choices."""

from typing import Any

from nodeforge_api.legacy_graph import validate_graph as validate_legacy
from nodeforge_api.localization import message
from nodeforge_api.model_families import CATALOG
from nodeforge_api.models import Graph
from nodeforge_api.ports import validate_ports
from nodeforge_api.storage import Store


def validate_graph(graph: Graph, store: Store) -> dict[str, Any]:
    incompatible = [
        n
        for n in graph.nodes
        if n.kind == "model"
        and n.params.algorithm not in CATALOG.get(n.params.task, [])
    ]
    if incompatible:
        return {
            "valid": False,
            "errors": [
                message("runtime.choose_an_algorithm_compatible_with_the_model_17ca89")
            ],
            "order": [],
        }
    if graph.version == 1 and any(
        n.kind == "model"
        and n.params.algorithm
        not in (
            "random_forest",
            "decision_tree",
            "logistic_regression",
            "linear_regression",
            "pix2pix",
        )
        for n in graph.nodes
    ):
        return {
            "valid": False,
            "errors": [
                message("graph.named_port_nodes_require_graph_version_2_bb2e04")
            ],
            "order": [],
        }
    if graph.version == 1:
        if any(n.kind in ("extract", "denormalize", "script") for n in graph.nodes):
            return {
                "valid": False,
                "errors": [
                    message("graph.named_port_nodes_require_graph_version_2_bb2e04")
                ],
                "order": [],
            }
        return validate_legacy(graph, store)
    result = validate_ports(graph)
    for node in graph.nodes:
        if node.kind == "dataset":
            try:
                store.get("datasets", node.params.dataset_id)
            except KeyError:
                result["errors"].append(
                    message("graph.choose_an_available_dataset_e25d27")
                )
    for model in graph.nodes:
        if model.kind != "model" or model.params.task != "forecasting":
            continue
        ancestors, pending = set(), [model.id]
        while pending:
            current = pending.pop()
            for edge in graph.edges:
                if edge.target == current and edge.source not in ancestors:
                    ancestors.add(edge.source)
                    pending.append(edge.source)
        if any(
            n.id in ancestors
            and n.kind == "split"
            and n.params.strategy != "chronological"
            for n in graph.nodes
        ):
            result["errors"].append(message("forecasting.chronological"))
    result["valid"] = not result["errors"]
    return result

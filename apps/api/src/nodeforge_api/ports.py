"""Shared port contracts. Compatibility is exact and independent of node order."""

from typing import Any

from nodeforge_api.localization import message
from nodeforge_api.models import Graph

# name, type, required. Models may receive a paired bundle OR aligned X/y ports.
PORTS: dict[str, dict[str, list[tuple[str, str, bool]]]] = {
    "dataset": {"inputs": [], "outputs": [("data", "dataset", False)]},
    "extract": {
        "inputs": [("data", "dataset", True)],
        "outputs": [
            ("pairs", "paired_data", False),
            ("input", "features", False),
            ("output", "targets", False),
        ],
    },
    "split": {
        "inputs": [
            ("dataset", "dataset", False),
            ("data", "paired_data", False),
            ("input", "features", False),
            ("output", "targets", False),
        ],
        "outputs": [
            ("training", "paired_data", False),
            ("testing", "paired_data", False),
            ("training_dataset", "dataset", False),
            ("testing_dataset", "dataset", False),
        ],
    },
    "preprocess": {
        "inputs": [
            ("data", "paired_data", True),
            ("transform", "normalization", False),
        ],
        "outputs": [
            ("data", "paired_data", False),
            ("transform", "normalization", False),
        ],
    },
    "denormalize": {
        "inputs": [
            ("data", "paired_data", False),
            ("predictions", "predictions", False),
            ("transform", "normalization", True),
        ],
        "outputs": [
            ("data", "paired_data", False),
            ("predictions", "predictions", False),
        ],
    },
    "model": {
        "inputs": [
            ("training", "paired_data", False),
            ("testing", "paired_data", False),
            ("training_input", "features", False),
            ("training_output", "targets", False),
        ],
        "outputs": [("model", "model", False), ("predictions", "predictions", False)],
    },
    "evaluate": {
        "inputs": [("predictions", "predictions", True)],
        "outputs": [("metrics", "metrics", False)],
    },
}


def catalog() -> dict[str, Any]:
    return {
        kind: {
            direction: [
                {"name": name, "type": type_, "required": required}
                for name, type_, required in ports
            ]
            for direction, ports in definition.items()
        }
        for kind, definition in PORTS.items()
    }


def node_ports(node: Any) -> dict[str, list[tuple[str, str, bool]]]:
    if node.kind != "script":
        return PORTS[node.kind]
    from nodeforge_api.scripts import inspect_script

    contract = inspect_script(node.params.source)
    return {
        direction: [(p["name"], p["type"], p["required"]) for p in contract[direction]]
        for direction in ("inputs", "outputs")
    }


def validate_ports(graph: Graph) -> dict[str, Any]:
    errors: list[str] = []
    nodes = {node.id: node for node in graph.nodes}
    if len(nodes) != len(graph.nodes):
        errors.append(message("ports.node_ids_must_be_unique_ad3cb5"))
    if not nodes:
        errors.append(message("ports.add_at_least_one_node_8b74b5"))
    if len({edge.id for edge in graph.edges}) != len(graph.edges):
        errors.append(message("ports.connection_ids_must_be_unique_5f2ac1"))
    definitions = {}
    for key, node in nodes.items():
        try:
            definitions[key] = node_ports(node)
        except ValueError as exc:
            errors.append(f"{key}: {exc}")
            definitions[key] = {"inputs": [], "outputs": []}
    incoming: dict[str, dict[str, str]] = {key: {} for key in nodes}
    outgoing: dict[str, list[str]] = {key: [] for key in nodes}
    for edge in graph.edges:
        if edge.source not in nodes or edge.target not in nodes:
            errors.append(message("ports.a_connection_refers_to_a_missing_node_1a7119"))
            continue
        outputs = {p[0]: p[1] for p in definitions[edge.source]["outputs"]}
        inputs = {p[0]: p[1] for p in definitions[edge.target]["inputs"]}
        if edge.sourceHandle not in outputs or edge.targetHandle not in inputs:
            errors.append(
                message("ports.choose_a_named_input_and_output_port_for_ever_f9bb93")
            )
            continue
        if outputs[edge.sourceHandle] != inputs[edge.targetHandle]:
            errors.append(
                message(
                    "ports.incompatible_ports_value_value_912dec",
                    value1=f"{outputs[edge.sourceHandle]}",
                    value2=f"{inputs[edge.targetHandle]}",
                )
            )
        if edge.targetHandle in incoming[edge.target]:
            errors.append(
                message(
                    "ports.input_value_accepts_only_one_connection_635710",
                    value1=f"{edge.targetHandle}",
                )
            )
        incoming[edge.target][edge.targetHandle] = edge.source
        outgoing[edge.source].append(edge.target)
    for key, node in nodes.items():
        connected = incoming[key]
        for name, _type, required in definitions[key]["inputs"]:
            if required and name not in connected:
                errors.append(
                    message(
                        "ports.value_connect_required_input_value_baecc8",
                        value1=f"{node.kind}",
                        value2=f"{name}",
                    )
                )
        if node.kind in ("split", "model"):
            paired = "data" if node.kind == "split" else "training"
            x, y = (
                ("input", "output")
                if node.kind == "split"
                else ("training_input", "training_output")
            )
            raw = node.kind == "split" and "dataset" in connected
            if raw and any(port in connected for port in (paired, x, y)):
                errors.append(
                    message(
                        "ports.split_select_raw_dataset_or_extracted_data_in_c9652a"
                    )
                )
            if (
                not raw
                and paired not in connected
                and not (x in connected and y in connected)
            ):
                errors.append(
                    message(
                        "ports.value_connect_value_data_or_both_value_and_va_504c9f",
                        value1=f"{node.kind}",
                        value2=f"{paired}",
                        value3=f"{x}",
                        value4=f"{y}",
                    )
                )
            if paired in connected and (x in connected or y in connected):
                errors.append(
                    message(
                        "ports.value_use_paired_data_or_separate_x_y_not_bot_3b1e4c",
                        value1=f"{node.kind}",
                    )
                )
        if node.kind == "denormalize" and (
            ("data" in connected) == ("predictions" in connected)
        ):
            errors.append(
                message("ports.de_normalization_connect_either_data_or_predi_cb17c4")
            )
        if (
            node.kind == "model"
            and "testing" not in connected
            and any(
                e.source == key and e.sourceHandle == "predictions" for e in graph.edges
            )
        ):
            errors.append(
                message("ports.connect_testing_data_to_produce_model_predict_2da855")
            )
        if (
            node.kind == "denormalize"
            and "transform" in connected
            and nodes[connected["transform"]].kind not in ("preprocess", "script")
        ):
            errors.append(
                message("ports.de_normalization_must_reference_a_normalizati_d2f3b9")
            )
    degree = {key: 0 for key in nodes}
    for targets in outgoing.values():
        for target in targets:
            degree[target] += 1
    ready = [key for key, value in degree.items() if not value]
    order: list[str] = []
    while ready:
        key = ready.pop(0)
        order.append(key)
        for target in outgoing[key]:
            degree[target] -= 1
            if not degree[target]:
                ready.append(target)
    if len(order) != len(nodes):
        errors.append(message("ports.the_graph_contains_a_cycle_e6726f"))
    return {"valid": not errors, "errors": list(dict.fromkeys(errors)), "order": order}

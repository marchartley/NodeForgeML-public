"""Backend-authoritative graph validation and deterministic execution order."""

from typing import Any

from nodeforge_api.images import paired_images
from nodeforge_api.localization import message
from nodeforge_api.models import KINDS, DatasetNode, Graph, ModelNode
from nodeforge_api.storage import Store


def validate_graph(graph: Graph, store: Store) -> dict[str, Any]:
    errors: list[str] = []
    nodes = {node.id: node for node in graph.nodes}
    if len(nodes) != len(graph.nodes):
        errors.append(message("legacy_graph.node_ids_must_be_unique_ad3cb5"))
    if len({edge.id for edge in graph.edges}) != len(graph.edges):
        errors.append(message("legacy_graph.connection_ids_must_be_unique_5f2ac1"))
    for kind in KINDS:
        if sum(node.kind == kind for node in graph.nodes) != 1:
            errors.append(
                message(
                    "legacy_graph.include_exactly_one_value_node_771ebb",
                    value1=f"{kind}",
                )
            )
    incoming: dict[str, list[str]] = {identifier: [] for identifier in nodes}
    outgoing: dict[str, list[str]] = {identifier: [] for identifier in nodes}
    pairs: set[tuple[str, str]] = set()
    for edge in graph.edges:
        if edge.source not in nodes or edge.target not in nodes:
            errors.append(
                message("legacy_graph.a_connection_refers_to_a_missing_node_1a7119")
            )
            continue
        pair = (edge.source, edge.target)
        if pair in pairs:
            errors.append(message("legacy_graph.duplicate_connection_44704f"))
        pairs.add(pair)
        source, target_node = nodes[edge.source], nodes[edge.target]
        if KINDS.index(target_node.kind) != KINDS.index(source.kind) + 1:
            errors.append(
                message(
                    "legacy_graph.incompatible_connection_value_value_b216d8",
                    value1=f"{source.kind}",
                    value2=f"{target_node.kind}",
                )
            )
        incoming[edge.target].append(edge.source)
        outgoing[edge.source].append(edge.target)
    degrees = {key: len(value) for key, value in incoming.items()}
    ready = [key for key, degree in degrees.items() if degree == 0]
    order: list[str] = []
    while ready:
        identifier = ready.pop(0)
        order.append(identifier)
        for target_id in outgoing[identifier]:
            degrees[target_id] -= 1
            if degrees[target_id] == 0:
                ready.append(target_id)
    if len(order) != len(nodes):
        errors.append(message("legacy_graph.the_graph_contains_a_cycle_e6726f"))
    for node in graph.nodes:
        expected_in = 0 if node.kind == "dataset" else 1
        expected_out = 0 if node.kind == "evaluate" else 1
        if (
            len(incoming[node.id]) != expected_in
            or len(outgoing[node.id]) != expected_out
        ):
            errors.append(
                message(
                    "legacy_graph.connect_value_into_the_dataset_split_preproce_30a65b",
                    value1=f"{node.kind}",
                )
            )
    dataset_node = next(
        (node for node in graph.nodes if isinstance(node, DatasetNode)), None
    )
    if dataset_node:
        params = dataset_node.params
        try:
            dataset = store.get("datasets", params.dataset_id)
            model = next((n for n in graph.nodes if isinstance(n, ModelNode)), None)
            is_image_task = (
                model is not None and model.params.task == "image_translation"
            )
            if dataset.get("type") == "images" or is_image_task:
                if (
                    not model
                    or model.params.task != "image_translation"
                    or model.params.algorithm != "pix2pix"
                ):
                    errors.append(
                        message(
                            "legacy_graph.image_datasets_require_the_pix2pix_image_tran_c8b7a9"
                        )
                    )
                try:
                    paired_images(
                        dataset,
                        params.input_dir,
                        params.output_dir,
                        params.pairing_layout,
                        params.input_half,
                    )
                except ValueError as exc:
                    errors.append(str(exc))
                return {
                    "valid": not errors,
                    "errors": list(dict.fromkeys(errors)),
                    "order": order,
                }
            names = {column["name"] for column in dataset["columns"]}
            if params.target not in names:
                errors.append(
                    message(
                        "legacy_graph.choose_a_target_column_that_exists_in_the_dat_4a20ab"
                    )
                )
            if params.target in params.features:
                errors.append(
                    message("legacy_graph.the_target_cannot_also_be_a_feature_a07b32")
                )
            if len(set(params.features)) != len(params.features):
                errors.append(
                    message("legacy_graph.feature_columns_must_be_unique_bd1118")
                )
            if set(params.features) - names:
                errors.append(
                    message(
                        "legacy_graph.a_feature_column_does_not_exist_in_this_datas_cd1b09"
                    )
                )
            if not (
                set(params.features) if params.features else names - {params.target}
            ):
                errors.append(
                    message("legacy_graph.select_at_least_one_feature_column_fe2adc")
                )
            target = next(
                (c for c in dataset["columns"] if c["name"] == params.target), None
            )
            if target and target["missing"]:
                errors.append(
                    message(
                        "legacy_graph.the_target_contains_missing_values_choose_a_c_652a70"
                    )
                )
            model = next((n for n in graph.nodes if isinstance(n, ModelNode)), None)
            if model and target:
                if (
                    model.params.task == "classification"
                    and not 2 <= target["unique"] <= 100
                ):
                    errors.append(
                        message(
                            "legacy_graph.classification_needs_a_target_with_2_100_dist_026f08"
                        )
                    )
                if model.params.task == "regression" and target["type"] != "numeric":
                    errors.append(
                        message("legacy_graph.regression_needs_a_numeric_target_55afcb")
                    )
        except KeyError:
            errors.append(message("legacy_graph.choose_an_available_dataset_e25d27"))
    for node in graph.nodes:
        if isinstance(node, ModelNode):
            if (
                node.params.algorithm == "pix2pix"
                and node.params.task != "image_translation"
            ):
                errors.append(
                    message(
                        "legacy_graph.pix2pix_is_only_available_for_image_translati_4c9946"
                    )
                )
            if (
                node.params.task == "regression"
                and node.params.algorithm == "logistic_regression"
            ):
                errors.append(
                    message(
                        "legacy_graph.logistic_regression_is_only_available_for_cla_fa28e9"
                    )
                )
            if (
                node.params.task == "classification"
                and node.params.algorithm == "linear_regression"
            ):
                errors.append(
                    message(
                        "legacy_graph.linear_regression_is_only_available_for_regre_4d7769"
                    )
                )
    return {"valid": not errors, "errors": list(dict.fromkeys(errors)), "order": order}

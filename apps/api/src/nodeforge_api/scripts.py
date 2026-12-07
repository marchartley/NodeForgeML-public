"""Inspect Python node declarations without importing or executing their code."""

import ast
import json
import re
from typing import Any

from nodeforge_api.localization import message

TYPES = frozenset(
    {
        "dataset",
        "paired_data",
        "features",
        "targets",
        "normalization",
        "model",
        "predictions",
        "metrics",
    }
)


def inspect_script(source: str) -> dict[str, Any]:
    if len(source.encode("utf-8")) > 65536:
        raise ValueError(
            message("scripts.python_scripts_must_be_at_most_64_kib_621255")
        )
    declaration = None
    for line in source.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if not stripped.startswith("#"):
            break
        if stripped.startswith("# nodeforge:"):
            if declaration is not None:
                raise ValueError(
                    message("scripts.declare_exactly_one_nodeforge_header_a533d5")
                )
            try:
                declaration = json.loads(stripped.partition(":")[2].strip())
            except json.JSONDecodeError as exc:
                raise ValueError(
                    message(
                        "scripts.the_nodeforge_header_must_contain_valid_json_f409cf"
                    )
                ) from exc
    if not isinstance(declaration, dict) or declaration.get("version") != 1:
        raise ValueError(
            message("scripts.start_with_nodeforge_version_1_inputs_outputs_158038")
        )
    if set(declaration) - {"version", "name", "description", "inputs", "outputs"}:
        raise ValueError(
            message("scripts.unknown_field_in_the_nodeforge_header_a470f7")
        )
    name = declaration.get("name", message("scripts.python_script_2d49b5"))
    description = declaration.get("description", "")
    if (
        not isinstance(name, str)
        or not 1 <= len(name) <= 100
        or not isinstance(description, str)
        or len(description) > 2000
    ):
        raise ValueError(
            message("scripts.use_a_name_of_1_100_characters_and_a_descript_55b9c1")
        )
    result: dict[str, Any] = dict(version=1, name=name, description=description)
    for direction in ("inputs", "outputs"):
        ports = declaration.get(direction)
        if (
            not isinstance(ports, dict)
            or len(ports) > 16
            or (direction == "outputs" and not ports)
        ):
            raise ValueError(
                message("scripts.declare_input_and_output_objects_with_at_most_c965ac")
            )
        result[direction] = []
        for key, value in ports.items():
            if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,39}", key):
                raise ValueError(
                    message("scripts.invalid_port_name_value_966795", value1=f"{key!r}")
                )
            spec = {"type": value} if isinstance(value, str) else value
            if (
                not isinstance(spec, dict)
                or set(spec) - {"type", "required"}
                or not isinstance(spec.get("type"), str)
                or spec.get("type") not in TYPES
                or not isinstance(spec.get("required", True), bool)
            ):
                raise ValueError(
                    message(
                        "scripts.invalid_type_required_declaration_for_port_va_75c8d0",
                        value1=f"{key}",
                    )
                )
            result[direction].append(
                dict(name=key, type=spec["type"], required=spec.get("required", True))
            )
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(
            message(
                "scripts.python_syntax_error_on_line_value_value_493015",
                value1=f"{exc.lineno}",
                value2=f"{exc.msg}",
            )
        ) from exc
    if not any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body):
        raise ValueError(
            message("scripts.define_a_top_level_run_inputs_context_functio_8f8895")
        )
    return result


def validate_outputs(outputs: Any, contract: dict[str, Any]) -> None:
    if not isinstance(outputs, dict):
        raise ValueError(
            message("scripts.script_run_must_return_a_dictionary_keyed_by__044cb9")
        )
    expected = {port["name"]: port for port in contract["outputs"]}
    if outputs.keys() - expected.keys():
        raise ValueError(
            message("scripts.script_returned_undeclared_output_ports_f56654")
        )
    for name, port in expected.items():
        if name not in outputs:
            if port["required"]:
                raise ValueError(
                    message(
                        "scripts.script_did_not_return_required_output_value_bffc63",
                        value1=f"{name}",
                    )
                )
            continue
        value = outputs[name]
        if not isinstance(value, dict) or value.get("type") != port["type"]:
            raise ValueError(
                message(
                    "scripts.script_output_value_must_be_a_value_payload_53b7c3",
                    value1=f"{name}",
                    value2=f"{port['type']}",
                )
            )
        required = {
            "dataset": {"dataset", "frame"},
            "paired_data": {"mode", "ids", "dataset"},
            "features": {"data", "ids", "bundle"},
            "targets": {"data", "ids", "bundle"},
            "normalization": {"id", "mode", "params", "y_offset", "y_scale"},
            "model": {"result"},
            "predictions": {"result", "scope"},
            "metrics": {"metrics", "result"},
        }[port["type"]]
        if required - value.keys():
            raise ValueError(
                message(
                    "scripts.script_output_value_is_missing_value_9cfed8",
                    value1=f"{name}",
                    value2=f"{sorted(required - value.keys())}",
                )
            )
        if port["type"] in ("paired_data", "features", "targets"):
            ids = value["ids"]
            if (
                not isinstance(ids, list)
                or any(not isinstance(i, str) for i in ids)
                or len(set(ids)) != len(ids)
            ):
                raise ValueError(
                    message(
                        "scripts.script_output_value_needs_unique_string_sampl_fba316",
                        value1=f"{name}",
                    )
                )
            arrays = (
                [value["data"]]
                if port["type"] != "paired_data"
                else [value["pairs"]]
                if value["mode"] == "images"
                else [value["X"], value["y"]]
            )
            if any(len(a) != len(ids) for a in arrays):
                raise ValueError(
                    message(
                        "scripts.script_output_value_sample_counts_do_not_matc_1dd030",
                        value1=f"{name}",
                    )
                )
        if port["type"] == "metrics":
            json.dumps(value["metrics"], allow_nan=False)

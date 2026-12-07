"""Cancellable subprocesses for trusted local code, with bounded captured logs."""

import hashlib
import json
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from nodeforge_api.localization import language, message
from nodeforge_api.scripts import inspect_script, validate_outputs
from nodeforge_api.storage import now


def execute_script(
    worker: Any, run: dict[str, Any], node: Any, inputs: dict[str, Any], directory: Path
) -> dict[str, Any]:
    if not run.get("allow_scripts"):
        raise ValueError(
            message(
                "script_execution.this_run_requires_explicit_permission_to_exec_487ae4"
            )
        )
    source = node.params.source
    contract = inspect_script(source)
    destination = directory / (
        "script-" + hashlib.sha256(node.id.encode()).hexdigest()[:12]
    )
    destination.mkdir(exist_ok=True)
    source_path = destination / "source.py"
    source_path.write_text(source)
    input_path, output_path = destination / "inputs.pkl", destination / "outputs.pkl"
    context_path = destination / "context.json"
    context = dict(
        run_id=run["id"],
        node_id=node.id,
        artifact_dir=str(destination.resolve()),
        seed=42,
        device="cpu",
        language=language(),
    )
    context_path.write_text(json.dumps(context))
    with input_path.open("wb") as stream:
        pickle.dump(inputs, stream, protocol=pickle.HIGHEST_PROTOCOL)
    environment = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[1])
        + os.pathsep
        + os.environ.get("PYTHONPATH", ""),
        "PYTHONUNBUFFERED": "1",
    }
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "nodeforge_api.script_runner",
            str(source_path.resolve()),
            str(input_path.resolve()),
            str(output_path.resolve()),
            str(context_path.resolve()),
        ],
        cwd=destination,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    chunks: deque[bytes] = deque(maxlen=64)

    def drain() -> None:
        assert process.stdout is not None
        while chunk := process.stdout.read(1024):
            chunks.append(chunk)

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    started = time.monotonic()
    try:
        while process.poll() is None:
            worker.checkpoint(run["id"])
            if time.monotonic() - started > node.params.timeout_seconds:
                raise ValueError(
                    message(
                        "script_execution.script_exceeded_its_value_second_timeout_d7efd5",
                        value1=f"{node.params.timeout_seconds}",
                    )
                )
            time.sleep(0.05)
        reader.join(timeout=2)
        log = b"".join(chunks).decode("utf-8", errors="replace")[-65536:]
        (destination / "console.txt").write_text(log)
        current = worker.store.get(getattr(worker, "run_table", "runs"), run["id"])
        worker.update(
            run["id"],
            logs=[
                *current["logs"],
                {
                    "time": now(),
                    "message": message(
                        "script_execution.python_value_value_ff27f9",
                        value1=f"{node.id}",
                        value2=f"{log[-8000:] or '(no console output)'}",
                    ),
                },
            ],
        )
        if process.returncode:
            raise ValueError(
                message(
                    "script_execution.python_node_value_failed_exit_value_value_737429",
                    value1=f"{node.id}",
                    value2=f"{process.returncode}",
                    value3=f"{log[-4000:]}",
                )
            )
        with output_path.open("rb") as result_stream:
            outputs: dict[str, Any] = pickle.load(result_stream)
        validate_outputs(outputs, contract)
        return outputs
    finally:
        # Also terminate spawned children, including after the parent exits normally.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        reader.join(timeout=2)
        if process.stdout is not None:
            process.stdout.close()
        for transport in (input_path, output_path, context_path):
            transport.unlink(missing_ok=True)

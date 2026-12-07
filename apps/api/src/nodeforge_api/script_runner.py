"""Private worker entry point. Only launched after explicit trusted-script consent."""

import json
import pickle
import runpy
import sys
from pathlib import Path

from nodeforge_api.localization import set_language
from nodeforge_api.scripts import inspect_script, validate_outputs


def main() -> None:
    source, input_path, output_path, context_path = map(Path, sys.argv[1:])
    contract = inspect_script(source.read_text())
    with input_path.open("rb") as stream:
        inputs = pickle.load(
            stream
        )  # Trusted local process transport, never an upload.
    context = json.loads(context_path.read_text())
    set_language(context.get("language", "en"))
    outputs = runpy.run_path(str(source))["run"](inputs, context)
    validate_outputs(outputs, contract)
    with output_path.open("wb") as stream:
        pickle.dump(outputs, stream, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    main()

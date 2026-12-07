import { t } from "./i18n";
import { useTranslation } from "react-i18next";
import { useEffect, useId, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Handle, Position } from "@xyflow/react";
import { portColors, type Port } from "./ports";
import { pretty, titles, type Kind } from "./types";
export function portHelp(
  kind: Kind,
  port: Port,
  direction: "inputs" | "outputs",
): string {
  const help: Record<string, string> = {
    "dataset.outputs.data": t("portslot.help.dataset.outputs.data"),
    "extract.inputs.data": t("portslot.help.extract.inputs.data"),
    "extract.outputs.pairs": t("portslot.help.extract.outputs.pairs"),
    "extract.outputs.input": t("portslot.help.extract.outputs.input"),
    "extract.outputs.output": t("portslot.help.extract.outputs.output"),
    "split.inputs.dataset": t("portslot.help.split.inputs.dataset"),
    "split.inputs.data": t("portslot.help.split.inputs.data"),
    "split.inputs.input": t("portslot.help.split.inputs.input"),
    "split.inputs.output": t("portslot.help.split.inputs.output"),
    "split.outputs.training": t("portslot.help.split.outputs.training"),
    "split.outputs.testing": t("portslot.help.split.outputs.testing"),
    "split.outputs.training_dataset": t(
      "portslot.help.split.outputs.training_dataset",
    ),
    "split.outputs.testing_dataset": t(
      "portslot.help.split.outputs.testing_dataset",
    ),
    "preprocess.inputs.data": t("portslot.help.preprocess.inputs.data"),
    "preprocess.inputs.transform": t(
      "portslot.help.preprocess.inputs.transform",
    ),
    "preprocess.outputs.data": t("portslot.help.preprocess.outputs.data"),
    "preprocess.outputs.transform": t(
      "portslot.help.preprocess.outputs.transform",
    ),
    "denormalize.inputs.transform": t(
      "portslot.help.denormalize.inputs.transform",
    ),
    "denormalize.inputs.data": t("portslot.help.denormalize.inputs.data"),
    "denormalize.inputs.predictions": t(
      "portslot.help.denormalize.inputs.predictions",
    ),
    "denormalize.outputs.data": t("portslot.help.denormalize.outputs.data"),
    "denormalize.outputs.predictions": t(
      "portslot.help.denormalize.outputs.predictions",
    ),
    "model.inputs.training": t("portslot.help.model.inputs.training"),
    "model.inputs.training_input": t(
      "portslot.help.model.inputs.training_input",
    ),
    "model.inputs.training_output": t(
      "portslot.help.model.inputs.training_output",
    ),
    "model.inputs.testing": t("portslot.help.model.inputs.testing"),
    "model.outputs.model": t("portslot.help.model.outputs.model"),
    "model.outputs.predictions": t("portslot.help.model.outputs.predictions"),
    "evaluate.inputs.predictions": t(
      "portslot.help.evaluate.inputs.predictions",
    ),
    "evaluate.outputs.metrics": t("portslot.help.evaluate.outputs.metrics"),
  };
  return (
    help[`${kind}.${direction}.${port.name}`] || t("portslot.script_port_help")
  );
}
export function PortSlot({
  kind,
  port,
  direction,
  legacy = false,
}: {
  kind: Kind;
  port: Port;
  direction: "inputs" | "outputs";
  legacy?: boolean;
}) {
  useTranslation();
  const anchor = useRef<HTMLDivElement>(null);
  const timer = useRef<number | null>(null);
  const id = useId();
  const [position, setPosition] = useState<{
    left: number;
    top: number;
  } | null>(null);
  const hide = () => {
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = null;
    setPosition(null);
  };
  const show = () => {
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => {
      const rect = anchor.current?.getBoundingClientRect();
      if (rect)
        setPosition({
          left: Math.max(8, Math.min(rect.left, window.innerWidth - 328)),
          top:
            rect.bottom + 180 < window.innerHeight
              ? rect.bottom + 8
              : Math.max(8, rect.top - 160),
        });
    }, 500);
  };
  useEffect(
    () => () => {
      if (timer.current !== null) window.clearTimeout(timer.current);
    },
    [],
  );
  const name = legacy
    ? titles[kind]
    : port.name === "pairs"
      ? t("portslot.paired_data")
      : pretty(port.name);
  return (
    <div
      ref={anchor}
      className={legacy ? `legacy-port-anchor ${direction}` : "port-row"}
      onPointerEnter={show}
      onPointerLeave={hide}
      onFocus={show}
      onBlur={hide}
      onPointerDown={hide}
      onKeyDown={(event) => {
        if (event.key === "Escape") hide();
      }}
    >
      <Handle
        id={legacy ? undefined : port.name}
        type={direction === "inputs" ? "target" : "source"}
        position={direction === "inputs" ? Position.Left : Position.Right}
        style={{ background: portColors[port.type] || "#aaa" }}
        tabIndex={0}
        aria-label={t("portslot.port_handle_label", {
          value1: name,
          value2: pretty(direction === "inputs" ? "input" : "output"),
        })}
        aria-describedby={position ? id : undefined}
      />
      {!legacy && (
        <>
          <span>{name}</span>
          <small>{pretty(port.type)}</small>
        </>
      )}
      {position &&
        createPortal(
          <div id={id} role="tooltip" className="port-tooltip" style={position}>
            <strong>
              {name}
              {t("portslot.port_direction_separator")}
              {direction === "inputs"
                ? t("portslot.input")
                : t("portslot.output")}
            </strong>
            <p>
              {legacy
                ? t(`portslot.legacy.${kind}.${direction}`)
                : portHelp(kind, port, direction)}
            </p>
            <small>
              {legacy ? t("portslot.legacy_data") : pretty(port.type)}
              {t("portslot.port_requirement_separator")}{" "}
              {direction === "outputs"
                ? t("portslot.output")
                : port.required
                  ? t("portslot.required_input")
                  : t("portslot.optional_input_label")}
            </small>
          </div>,
          document.body,
        )}
    </div>
  );
}

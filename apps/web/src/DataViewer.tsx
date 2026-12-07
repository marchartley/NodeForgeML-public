import { loadPlotly } from "./plotlyLoader";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
type Row = Record<string, string | number | null>;

export function DataViewer({
  rows,
  total = rows.length,
}: {
  rows: Row[];
  total?: number;
}) {
  const { t } = useTranslation();
  const columns = Object.keys(rows[0] || {}).filter((key) =>
    rows.some((row) => typeof row[key] === "number"),
  );
  const [x, setX] = useState("");
  const [y, setY] = useState("");
  const [color, setColor] = useState("");
  const [kind, setKind] = useState("scatter");
  const [error, setError] = useState("");
  const host = useRef<HTMLDivElement>(null);
  const xKey = columns.includes(x) ? x : columns[0];
  const yKey = columns.includes(y) ? y : columns[1] || columns[0];
  useEffect(() => {
    const element = host.current;
    if (!element || !xKey) return;
    let cancelled = false;
    let purge: (() => void) | undefined;
    void loadPlotly()
      .then(async ({ default: plot }) => {
        if (cancelled) return;
        purge = () => plot.purge(element);
        const valid = rows.filter(
          (row) =>
            typeof row[xKey] === "number" &&
            (kind === "histogram" || typeof row[yKey!] === "number"),
        );
        const colorValues = valid.map((row) => row[color]);
        const distinct = [
          ...new Set(
            colorValues.filter(
              (value) => value !== null && value !== undefined,
            ),
          ),
        ];
        const continuous =
          !!color &&
          distinct.length > 12 &&
          distinct.every((value) => typeof value === "number");
        const effectiveColor =
          color && Object.keys(rows[0] || {}).includes(color);
        const trace = (subset: Row[], name?: string, marker?: object) => ({
          x: subset.map((row) => row[xKey]),
          y: kind === "histogram" ? undefined : subset.map((row) => row[yKey!]),
          type: kind === "histogram" ? "histogram" : "scatter",
          mode: kind === "line" ? "lines+markers" : "markers",
          name,
          ...(marker ? { marker } : {}),
          ...(kind === "histogram" ? { opacity: 0.65 } : {}),
        });
        const traces = !effectiveColor
          ? [trace(valid)]
          : continuous && kind !== "histogram"
            ? [
                trace(
                  valid.filter((row) => typeof row[color] === "number"),
                  undefined,
                  {
                    color: valid
                      .filter((row) => typeof row[color] === "number")
                      .map((row) => row[color]),
                    colorscale: "Viridis",
                    showscale: true,
                    colorbar: { title: { text: color } },
                  },
                ),
                ...(valid.some((row) => row[color] == null)
                  ? [
                      trace(
                        valid.filter((row) => row[color] == null),
                        t("viewer.missing"),
                        { color: "#999999" },
                      ),
                    ]
                  : []),
              ]
            : [...new Set(colorValues)].map((value) =>
                trace(
                  valid.filter((row) => row[color] === value),
                  value == null ? t("viewer.missing") : String(value),
                ),
              );
        await plot.react(
          element,
          traces,
          {
            barmode: "overlay",
            legend: { title: { text: effectiveColor ? color : "" } },
            autosize: true,
            height: 360,
            margin: { t: 20, r: 20, b: 60, l: 60 },
            xaxis: { title: { text: xKey } },
            yaxis: {
              title: { text: kind === "histogram" ? t("viewer.count") : yKey },
            },
          },
          { responsive: true, displaylogo: false },
        );
      })
      .catch((error) => {
        if (!cancelled) setError(String(error));
      });
    return () => {
      cancelled = true;
      purge?.();
    };
  }, [rows, xKey, yKey, kind, color, t]);
  if (!columns.length) return null;
  return (
    <section aria-label={t("viewer.title")}>
      <h3>{t("viewer.title")}</h3>
      <p>{t("viewer.sample", { shown: rows.length, total })}</p>
      <div style={{ display: "flex", gap: 16, flexWrap: "wrap" }}>
        <label>
          {t("viewer.chart")}
          <select
            value={kind}
            onChange={(e) => {
              setKind(e.target.value);
              setColor("");
            }}
          >
            {["scatter", "line", "histogram"].map((value) => (
              <option key={value} value={value}>
                {t(`viewer.${value}`)}
              </option>
            ))}
          </select>
        </label>
        <label>
          {t("viewer.color")}
          <select value={color} onChange={(e) => setColor(e.target.value)}>
            <option value="">{t("viewer.none")}</option>
            {Object.keys(rows[0] || {})
              .filter(
                (key) =>
                  new Set(rows.map((row) => row[key])).size <= 30 ||
                  (kind !== "histogram" &&
                    rows.every(
                      (row) => row[key] == null || typeof row[key] === "number",
                    )),
              )
              .map((key) => (
                <option key={key}>{key}</option>
              ))}
          </select>
        </label>
        <label>
          {t("viewer.x")}
          <select value={xKey} onChange={(e) => setX(e.target.value)}>
            {columns.map((key) => (
              <option key={key}>{key}</option>
            ))}
          </select>
        </label>
        {kind !== "histogram" && (
          <label>
            {t("viewer.y")}
            <select value={yKey} onChange={(e) => setY(e.target.value)}>
              {columns.map((key) => (
                <option key={key}>{key}</option>
              ))}
            </select>
          </label>
        )}
      </div>
      {error && <p role="alert">{error}</p>}
      <div ref={host} />
    </section>
  );
}

export function DatasetPlot({ id }: { id: string }) {
  const [data, setData] = useState<{ rows: Row[]; total: number } | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    void fetch(`/api/v1/datasets/${id}/plot-data`, {
      signal: controller.signal,
    })
      .then(async (response) => {
        if (!response.ok) throw new Error(String(response.status));
        return response.json();
      })
      .then(setData)
      .catch((error) => {
        if (!controller.signal.aborted) setError(String(error));
      });
    return () => controller.abort();
  }, [id]);
  return error ? (
    <p role="alert">{error}</p>
  ) : data ? (
    <DataViewer key={id} {...data} />
  ) : null;
}

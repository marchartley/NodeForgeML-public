import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { loadPlotly } from "./plotlyLoader";
export function DiagnosticPlot({
  title,
  traces,
  x,
  y,
}: {
  title: string;
  traces: object[];
  x: string;
  y: string;
}) {
  const { t } = useTranslation();
  const element = useRef<HTMLDivElement>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    const host = element.current;
    if (!host) return;
    let cancelled = false;
    let purge: (() => void) | undefined;
    void loadPlotly()
      .then(async ({ default: plot }) => {
        if (cancelled) return;
        purge = () => plot.purge(host);
        await plot.react(
          host,
          traces,
          {
            height: 330,
            margin: { t: 20, b: 60, l: 65, r: 20 },
            xaxis: { title: { text: x } },
            yaxis: { title: { text: y } },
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
  }, [traces, x, y]);
  const download = async () => {
    try {
      const { default: plot } = await loadPlotly();
      if (!element.current) return;
      const url = await plot.toImage(element.current, {
        format: "svg",
        width: 1000,
        height: 600,
      });
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = `${title}.svg`;
      anchor.click();
    } catch (error) {
      setError(String(error));
    }
  };
  return (
    <section>
      <h3>{title}</h3>
      <button
        className="button secondary compact"
        onClick={() => void download()}
      >
        {t("evaluation.export_chart")}
      </button>
      {error && <p role="alert">{error}</p>}
      <div ref={element} aria-label={title} />
    </section>
  );
}

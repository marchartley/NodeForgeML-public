import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";

export function ImageComparison({ src }: { src: string }) {
  const { t } = useTranslation();
  const [mode, setMode] = useState("slider");
  const [split, setSplit] = useState(50);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const drag = useRef<{ x: number; y: number } | null>(null);
  const tile = (column: number, extra: object = {}) => (
    <div
      style={{ position: "absolute", inset: 0, overflow: "hidden", ...extra }}
    >
      <div
        style={{
          width: "100%",
          height: "100%",
          backgroundImage: `url(${src})`,
          backgroundSize: "300% 100%",
          backgroundPosition: `${column * 50}% 0`,
          transform: `translate(${pan.x}px,${pan.y}px) scale(${zoom})`,
        }}
      />
    </div>
  );
  const viewport = (children: React.ReactNode) => (
    <div
      style={{
        position: "relative",
        aspectRatio: "1",
        width: "100%",
        overflow: "hidden",
        background: "black",
        touchAction: "none",
        cursor: zoom > 1 ? "grab" : "default",
      }}
      onPointerDown={(event) => {
        drag.current = { x: event.clientX, y: event.clientY };
        event.currentTarget.setPointerCapture(event.pointerId);
      }}
      onPointerMove={(event) => {
        if (!drag.current) return;
        const dx = event.clientX - drag.current.x,
          dy = event.clientY - drag.current.y;
        drag.current = { x: event.clientX, y: event.clientY };
        setPan((old) => ({ x: old.x + dx, y: old.y + dy }));
      }}
      onPointerUp={() => {
        drag.current = null;
      }}
      onPointerCancel={() => {
        drag.current = null;
      }}
    >
      {children}
    </div>
  );
  return (
    <details>
      <summary>{t("evaluation.image_compare")}</summary>
      <label>
        {t("evaluation.image_mode")}
        <select value={mode} onChange={(event) => setMode(event.target.value)}>
          {["slider", "side", "difference", "overlay"].map((mode) => (
            <option key={mode} value={mode}>
              {t(`evaluation.image.${mode}`)}
            </option>
          ))}
        </select>
      </label>
      <label>
        {t("evaluation.zoom")}
        <input
          type="range"
          min="1"
          max="4"
          step="0.1"
          value={zoom}
          onChange={(event) => setZoom(Number(event.target.value))}
        />
      </label>
      <button
        className="button secondary compact"
        onClick={() => {
          setZoom(1);
          setPan({ x: 0, y: 0 });
        }}
      >
        {t("evaluation.reset_view")}
      </button>
      <p>{t("evaluation.image_hint")}</p>
      {mode === "side" ? (
        <div
          style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}
        >
          <div>
            <p>{t("evaluation.predicted")}</p>
            {viewport(tile(1))}
          </div>
          <div>
            <p>{t("evaluation.target_image")}</p>
            {viewport(tile(2))}
          </div>
        </div>
      ) : (
        viewport(
          <>
            {tile(1)}
            {tile(
              2,
              mode === "slider"
                ? { clipPath: `inset(0 0 0 ${split}%)` }
                : mode === "overlay"
                  ? { opacity: split / 100 }
                  : { mixBlendMode: "difference" },
            )}
          </>,
        )
      )}
      {(mode === "slider" || mode === "overlay") && (
        <label>
          {t("evaluation.position")}
          <input
            type="range"
            min="0"
            max="100"
            value={split}
            onChange={(event) => setSplit(Number(event.target.value))}
          />
        </label>
      )}
    </details>
  );
}

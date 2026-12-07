import { useState } from "react";
import { useTranslation } from "react-i18next";
import { api } from "./api";
import examples from "./examples.json";
import type { Dataset, SavedPipeline } from "./types";

export function ExampleGallery({
  onOpen,
}: {
  onOpen: (pipeline: SavedPipeline, dataset: Dataset) => void;
}) {
  const { t } = useTranslation();
  const [pending, setPending] = useState("");
  const [error, setError] = useState("");
  async function open(example: (typeof examples)[number]) {
    setPending(example.task);
    setError("");
    try {
      const fetchAsset = async (name: string) => {
        const response = await fetch(`/examples/${name}`);
        if (!response.ok) throw new Error(String(response.status));
        return response;
      };
      const body = await (await fetchAsset(`${example.task}.json`)).json();
      const dataset = example.data
        ? await api.upload(
            new File(
              [await (await fetchAsset(example.data)).blob()],
              example.data,
            ),
          )
        : await api.uploadDirectory(
            await Promise.all(
              example.images.map(
                async (path) =>
                  new File(
                    [await (await fetchAsset(path)).blob()],
                    path.split("/").at(-1)!,
                  ),
              ),
            ),
            {
              pairing_layout: "folders",
              paths: example.images.map((path) =>
                path.split("/").slice(1).join("/"),
              ),
            },
          );
      body.graph.nodes.find(
        (node: { kind: string }) => node.kind === "dataset",
      ).params.dataset_id = dataset.id;
      body.name = t(`families.task.${example.task}`);
      body.description = t(`gallery.description.${example.task}`);
      const pipeline = await api.save(body);
      onOpen(pipeline, dataset);
    } catch (error) {
      setError(String(error));
    } finally {
      setPending("");
    }
  }
  return (
    <div className="page">
      <h1>{t("gallery.title")}</h1>
      <p>{t("gallery.intro")}</p>
      <br />
      {error && <p role="alert">{error}</p>}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit,minmax(270px,1fr))",
          gap: 20,
        }}
      >
        {examples.map((example) => (
          <article className="panel" key={example.task} style={{ padding: 20 }}>
            <h2>{t(`families.task.${example.task}`)}</h2>
            <p>{t(`gallery.description.${example.task}`)}</p>
            <br />
            {/* <p className="field-hint">{t("gallery.offline")}</p> */}
            <button
              className="button primary"
              disabled={!!pending}
              onClick={() => void open(example)}
            >
              {t(pending === example.task ? "gallery.loading" : "gallery.open")}
            </button>
            {example.task === "text_classification" && (
              <>
                <p>
                  <a
                    href="https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
                    target="_blank"
                    rel="noreferrer"
                  >
                    {t("gallery.download")}
                  </a>
                </p>
                <p>{t("gallery.setup")}</p>
              </>
            )}
          </article>
        ))}
      </div>
    </div>
  );
}

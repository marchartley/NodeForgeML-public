import { pretty } from "./types";
import { t } from "./i18n";
import { useTranslation } from "react-i18next";
import { useEffect, useState } from "react";
import { api } from "./api";
import type { Dataset, ImageFile, Params } from "./types";
export function imageURL(dataset: Dataset, image: ImageFile) {
  return `/api/v1/datasets/${dataset.id}/images/${image.index}`;
}
export function ImageDatasetControls({
  dataset,
  params,
  update,
}: {
  dataset: Dataset;
  params: Params;
  update: (patch: Params) => void;
}) {
  useTranslation();
  const side = params.pairing_layout === "side_by_side";
  const folders = dataset.folders || [];
  const [preview, setPreview] = useState<{
    count: number;
    input: ImageFile;
    output: ImageFile;
  } | null>(null);
  const [issue, setIssue] = useState("");
  useEffect(() => {
    let current = true;
    setPreview(null);
    setIssue("");
    if (!params.input_dir || (!side && !params.output_dir)) return;
    void api
      .previewPairs(dataset.id, params)
      .then((result) => {
        if (current) setPreview(result);
      })
      .catch((error) => {
        if (current)
          setIssue(
            error instanceof Error
              ? error.message
              : t("imagecontrols.could_not_preview_pairs"),
          );
      });
    return () => {
      current = false;
    };
  }, [dataset.id, params, side]);
  const source = preview?.input;
  const target = preview?.output;
  return (
    <>
      <label>
        {t("imagecontrols.pair_layout")}
        <select
          value={params.pairing_layout || "folders"}
          onChange={(e) =>
            update({
              pairing_layout: e.target.value as Params["pairing_layout"],
              input_dir: e.target.value === "side_by_side" ? "." : "",
              output_dir: "",
            })
          }
        >
          <option value="side_by_side">
            {t("imagecontrols.side_by_side_image_pairs")}
          </option>
          <option value="folders">
            {t("imagecontrols.separate_input_output_folders")}
          </option>
        </select>
      </label>
      <label>
        {side
          ? t("imagecontrols.image_folder")
          : t("imagecontrols.input_image_folder")}
        <select
          value={params.input_dir || ""}
          onChange={(e) => update({ input_dir: e.target.value })}
        >
          <option value="">{t("imagecontrols.select_folder")}</option>
          {side && (
            <option value=".">
              {t("imagecontrols.directory_preview_scope")}
            </option>
          )}
          {folders.map((folder) => (
            <option key={folder} value={folder}>
              {folder}
            </option>
          ))}
        </select>
      </label>
      {side ? (
        <>
          <label>
            {t("imagecontrols.input_image_half")}
            <select
              value={params.input_half || "left"}
              onChange={(e) =>
                update({ input_half: e.target.value as "left" | "right" })
              }
            >
              <option value="left">{t("imagecontrols.left_half_input")}</option>
              <option value="right">
                {t("imagecontrols.right_half_input")}
              </option>
            </select>
          </label>
          <div className="tip">
            {t("imagecontrols.output_half_help", {
              half: pretty(params.input_half === "right" ? "left" : "right"),
            })}
          </div>
        </>
      ) : (
        <>
          <label>
            {t("imagecontrols.output_image_folder")}
            <select
              value={params.output_dir || ""}
              onChange={(e) => update({ output_dir: e.target.value })}
            >
              <option value="">{t("imagecontrols.select_folder")}</option>
              {folders.map((folder) => (
                <option key={folder} value={folder}>
                  {folder}
                </option>
              ))}
            </select>
          </label>
          <p className="field-hint">
            {t("imagecontrols.separate_folder_matching_hint")}
          </p>
        </>
      )}
      {issue && (
        <p className="field-hint pair-issue" role="status">
          {issue}
        </p>
      )}
      {preview && (
        <p className="field-hint">
          {t("imagecontrols.matched_pairs_summary", {
            value1: preview.count.toLocaleString(),
          })}
        </p>
      )}
      {source && target && (
        <>
          <div className="paired-example">
            <figure>
              <div
                className={
                  side ? `image-half ${params.input_half || "left"}` : ""
                }
              >
                <img
                  src={imageURL(dataset, source)}
                  alt={t("imagecontrols.selected_input_image")}
                />
              </div>
              <figcaption>{t("imagecontrols.input")}</figcaption>
            </figure>
            <figure>
              <div
                className={
                  side
                    ? `image-half ${params.input_half === "right" ? "left" : "right"}`
                    : ""
                }
              >
                <img
                  src={imageURL(dataset, target)}
                  alt={t("imagecontrols.selected_target_image")}
                />
              </div>
              <figcaption>{t("imagecontrols.expected_output")}</figcaption>
            </figure>
          </div>
          <p className="field-hint">
            {t("imagecontrols.pair_preview_example", {
              value1: source.path,
            })}
          </p>
        </>
      )}
    </>
  );
}
export function ImagePreprocessControls({
  params,
  update,
}: {
  params: Params;
  update: (patch: Params) => void;
}) {
  useTranslation();
  return (
    <>
      <label>
        {t("imagecontrols.training_image_size")}
        <select
          value={params.image_size || 128}
          onChange={(e) =>
            update({
              image_size: Number(e.target.value) as Params["image_size"],
            })
          }
        >
          <option value="64">{t("imagecontrols.size_fast_option")}</option>
          <option value="128">{t("imagecontrols.size_medium_option")}</option>
          <option value="256">{t("imagecontrols.size_original_option")}</option>
        </select>
      </label>
      <label>
        {t("imagecontrols.input_image_channels")}
        <select
          value={params.input_channels || 3}
          onChange={(e) =>
            update({ input_channels: Number(e.target.value) as 1 | 3 })
          }
        >
          <option value="3">{t("imagecontrols.rgb_option")}</option>
          <option value="1">{t("imagecontrols.grayscale_option")}</option>
        </select>
      </label>
      <label>
        {t("imagecontrols.output_image_channels")}
        <select
          value={params.output_channels || 3}
          onChange={(e) =>
            update({ output_channels: Number(e.target.value) as 1 | 3 })
          }
        >
          <option value="3">{t("imagecontrols.rgb_option")}</option>
          <option value="1">{t("imagecontrols.grayscale_option")}</option>
        </select>
      </label>
      <label>
        {t("imagecontrols.target_resize_interpolation")}
        <select
          value={params.output_interpolation || "bicubic"}
          onChange={(e) =>
            update({
              output_interpolation: e.target
                .value as Params["output_interpolation"],
            })
          }
        >
          <option value="bicubic">{t("imagecontrols.bicubic_option")}</option>
          <option value="nearest">{t("imagecontrols.nearest_option")}</option>
        </select>
      </label>
      <label className="check">
        <input
          type="checkbox"
          checked={params.horizontal_flip ?? true}
          onChange={(e) => update({ horizontal_flip: e.target.checked })}
        />
        {t("imagecontrols.random_horizontal_flip")}
      </label>
      <p className="field-hint">{t("imagecontrols.aligned_flip_hint")}</p>
    </>
  );
}

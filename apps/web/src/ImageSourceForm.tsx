import { t } from "./i18n";
import { useTranslation, Trans } from "react-i18next";
import { useRef, useState } from "react";
import { FolderOpen, Images, Upload } from "lucide-react";
import type { ImagePathInput, ImageUploadOptions } from "./types";
export function ImageSourceForm({
  busy,
  onUpload,
  onRegister,
}: {
  busy: boolean;
  onUpload: (files: File[], options?: ImageUploadOptions) => Promise<void>;
  onRegister: (body: ImagePathInput) => Promise<void>;
}) {
  useTranslation();
  const [mode, setMode] = useState<"upload" | "path">("upload");
  const [layout, setLayout] = useState<"side_by_side" | "folders">(
    "side_by_side",
  );
  const [half, setHalf] = useState<"left" | "right">("left");
  const [name, setName] = useState("");
  const [path, setPath] = useState("");
  const [inputPath, setInputPath] = useState("");
  const [outputPath, setOutputPath] = useState("");
  const [inputs, setInputs] = useState<File[]>([]);
  const [outputs, setOutputs] = useState<File[]>([]);
  const directory = useRef<HTMLInputElement>(null);
  const inputDirectory = useRef<HTMLInputElement>(null);
  const outputDirectory = useRef<HTMLInputElement>(null);
  const relative = (file: File) =>
    (file.webkitRelativePath || "").includes("/")
      ? file.webkitRelativePath.split("/").slice(1).join("/")
      : file.name;
  return (
    <section className="image-source-form">
      <div className="image-source-heading">
        <span className="upload-icon">
          <Images size={23} />
        </span>
        <div>
          <h3>{t("imagesourceform.image_import_title")}</h3>
          <p>{t("imagesourceform.image_import_intro")}</p>
        </div>
      </div>
      <div
        className="source-mode-buttons"
        role="group"
        aria-label={t("imagesourceform.image_data_source")}
      >
        <button
          className={mode === "upload" ? "active" : ""}
          aria-pressed={mode === "upload"}
          onClick={() => setMode("upload")}
        >
          <Upload size={14} />
          {t("imagesourceform.upload_images")}
        </button>
        <button
          className={mode === "path" ? "active" : ""}
          aria-pressed={mode === "path"}
          onClick={() => setMode("path")}
        >
          <FolderOpen size={14} />
          {t("imagesourceform.use_local_paths")}
        </button>
      </div>
      <div className="source-options">
        <label>
          {t("imagesourceform.image_pair_layout")}
          <select
            value={layout}
            onChange={(event) => setLayout(event.target.value as typeof layout)}
          >
            <option value="side_by_side">
              {t("imagesourceform.side_by_side_images")}
            </option>
            <option value="folders">
              {t("imagesourceform.separate_input_and_output")}
            </option>
          </select>
        </label>
        <label>
          {t("imagesourceform.dataset_name_optional")}
          <input
            value={name}
            maxLength={150}
            placeholder={t("imagesourceform.name_placeholder")}
            onChange={(event) => setName(event.target.value)}
          />
        </label>
        {layout === "side_by_side" && (
          <label>
            {t("imagesourceform.default_input_half")}
            <select
              value={half}
              onChange={(event) => setHalf(event.target.value as typeof half)}
            >
              <option value="left">
                {t("imagesourceform.left_half_is_input")}
              </option>
              <option value="right">
                {t("imagesourceform.right_half_is_input")}
              </option>
            </select>
          </label>
        )}
      </div>
      {mode === "path" ? (
        <form
          className="path-source-form"
          onSubmit={(event) => {
            event.preventDefault();
            void onRegister({
              name,
              pairing_layout: layout,
              input_half: half,
              path,
              input_path: inputPath,
              output_path: outputPath,
            });
          }}
        >
          <div className="source-options">
            {layout === "side_by_side" ? (
              <label>
                {t("imagesourceform.image_directory_path")}
                <input
                  required
                  value={path}
                  placeholder={t("imagesourceform.paired_path_placeholder")}
                  onChange={(event) => setPath(event.target.value)}
                />
              </label>
            ) : (
              <>
                <label>
                  {t("imagesourceform.input_directory_path")}
                  <input
                    required
                    value={inputPath}
                    placeholder={t("imagesourceform.input_path_placeholder")}
                    onChange={(event) => setInputPath(event.target.value)}
                  />
                </label>
                <label>
                  {t("imagesourceform.output_directory_path")}
                  <input
                    required
                    value={outputPath}
                    placeholder={t("imagesourceform.output_path_placeholder")}
                    onChange={(event) => setOutputPath(event.target.value)}
                  />
                </label>
              </>
            )}
          </div>
          <p className="field-hint">
            {
              <Trans
                i18nKey="imagesourceform.path_registration_hint"
                components={{ part0: <code /> }}
              />
            }
          </p>
          <button className="button primary" disabled={busy}>
            <FolderOpen size={14} />
            {busy
              ? t("imagesourceform.indexing_images")
              : t("imagesourceform.register_image_paths")}
          </button>
        </form>
      ) : (
        <>
          <p className="field-hint">
            {t("imagesourceform.upload_requirements")}
          </p>
          {layout === "side_by_side" ? (
            <>
              <button
                className="button secondary"
                disabled={busy}
                onClick={() => directory.current?.click()}
              >
                <FolderOpen size={15} />
                {busy
                  ? t("imagesourceform.importing")
                  : t("imagesourceform.choose_image_directory")}
              </button>
              <input
                ref={directory}
                aria-label={t("imagesourceform.select_image_directory")}
                type="file"
                multiple
                hidden
                {...{ webkitdirectory: "", directory: "" }}
                onChange={(event) => {
                  const files = Array.from(event.target.files || []);
                  if (files.length)
                    void onUpload(files, {
                      pairing_layout: layout,
                      input_half: half,
                      name,
                    });
                  event.target.value = "";
                }}
              />
            </>
          ) : (
            <>
              <div className="separate-upload-buttons">
                <button
                  className="button secondary"
                  disabled={busy}
                  onClick={() => inputDirectory.current?.click()}
                >
                  <FolderOpen size={14} />
                  {t("imagesourceform.select_input_folder")}
                  {inputs.length > 0
                    ? t("imagesourceform.selected_files_summary", {
                        value1: inputs.length,
                      })
                    : ""}
                </button>
                <button
                  className="button secondary"
                  disabled={busy}
                  onClick={() => outputDirectory.current?.click()}
                >
                  <FolderOpen size={14} />
                  {t("imagesourceform.select_output_folder")}
                  {outputs.length > 0
                    ? t("imagesourceform.selected_files_summary", {
                        value1: outputs.length,
                      })
                    : ""}
                </button>
              </div>
              <input
                ref={inputDirectory}
                aria-label={t("imagesourceform.select_input_image_directory")}
                type="file"
                multiple
                hidden
                {...{ webkitdirectory: "", directory: "" }}
                onChange={(event) => {
                  setInputs(Array.from(event.target.files || []));
                  event.target.value = "";
                }}
              />
              <input
                ref={outputDirectory}
                aria-label={t("imagesourceform.select_output_image_directory")}
                type="file"
                multiple
                hidden
                {...{ webkitdirectory: "", directory: "" }}
                onChange={(event) => {
                  setOutputs(Array.from(event.target.files || []));
                  event.target.value = "";
                }}
              />
              <button
                className="button primary"
                disabled={busy || !inputs.length || !outputs.length}
                onClick={() =>
                  void onUpload([...inputs, ...outputs], {
                    pairing_layout: "folders",
                    name:
                      name.trim() ||
                      t("imagesourceform.paired_image_directories"),
                    paths: [
                      ...inputs.map((file) => `input/${relative(file)}`),
                      ...outputs.map((file) => `output/${relative(file)}`),
                    ],
                  })
                }
              >
                <Upload size={14} />
                {busy
                  ? t("imagesourceform.importing")
                  : t("imagesourceform.upload_input_and_output_images")}
              </button>
            </>
          )}
        </>
      )}
    </section>
  );
}

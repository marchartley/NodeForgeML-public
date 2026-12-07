import { t } from "./i18n";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";

document.title = t("app.document_title");
import "./styles.css";
const rootElement = document.getElementById("root");
if (rootElement === null) {
  throw new Error(t("main.root_element_missing"));
}
createRoot(rootElement).render(
  <StrictMode>
    <App />
  </StrictMode>,
);

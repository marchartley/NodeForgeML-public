import i18n from "i18next";
import { initReactI18next } from "react-i18next";
import en from "./locales/en.json" with { type: "json" };

void i18n.use(initReactI18next).init({
  resources: { en: { translation: en } },
  lng: "en",
  fallbackLng: "en",
  keySeparator: false,
  nsSeparator: false,
  returnNull: false,
  initAsync: false,
  interpolation: { escapeValue: false },
  react: { useSuspense: false },
});
i18n.on("languageChanged", (language) => {
  if (typeof document !== "undefined") {
    document.documentElement.lang = language;
    document.title = i18n.t("app.document_title");
  }
});
export { i18n };
export function t(key: string, values: Record<string, unknown> = {}): string {
  return i18n.t(key, values) as string;
}
export async function setLanguage(
  language: string,
  translations?: Record<string, string>,
) {
  if (translations)
    i18n.addResourceBundle(language, "translation", translations, true, true);
  await i18n.changeLanguage(language);
  if (typeof document !== "undefined") document.documentElement.lang = language;
}

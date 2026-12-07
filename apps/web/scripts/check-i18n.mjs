import process from "node:process";
import fs from "node:fs";
import ts from "typescript";
const catalog = JSON.parse(fs.readFileSync("src/locales/en.json", "utf8"));
const failures = [];
const attributes = new Set([
  "aria-label",
  "aria-description",
  "title",
  "placeholder",
  "alt",
  "ariaLabel",
]);
for (const file of fs
  .readdirSync("src")
  .filter((name) => /\.(tsx|ts)$/.test(name) && !name.includes(".test."))) {
  const source = ts.createSourceFile(
    file,
    fs.readFileSync("src/" + file, "utf8"),
    ts.ScriptTarget.Latest,
    true,
    file.endsWith("tsx") ? ts.ScriptKind.TSX : ts.ScriptKind.TS,
  );
  const error = (node, text) =>
    failures.push(
      `${file}:${source.getLineAndCharacterOfPosition(node.getStart()).line + 1}: ${text}`,
    );
  const check = (node) => {
    if (
      ts.isCallExpression(node) &&
      ts.isIdentifier(node.expression) &&
      node.expression.text === "t" &&
      node.arguments[0] &&
      ts.isStringLiteral(node.arguments[0])
    ) {
      const key = node.arguments[0].text;
      if (!(key in catalog) && !(key + "_other" in catalog))
        error(node, `Missing catalog key ${key}`);
    }
    if (ts.isJsxText(node) && node.text.trim())
      error(node, "UI text must come from a locale catalog");
    if (ts.isJsxAttribute(node)) {
      const name = node.name.getText(source);
      if (
        attributes.has(name) &&
        node.initializer &&
        ts.isStringLiteral(node.initializer) &&
        node.initializer.text
      )
        error(node, "UI attributes must use a catalog key");
      if (
        name === "i18nKey" &&
        node.initializer &&
        ts.isStringLiteral(node.initializer) &&
        !(node.initializer.text in catalog)
      )
        error(node, `Missing rich-text key ${node.initializer.text}`);
    }
    ts.forEachChild(node, check);
  };
  check(source);
}
if (failures.length) {
  process.stderr.write(failures.join("\n") + "\n");
  process.exitCode = 1;
} else
  process.stdout.write(
    `Verified ${Object.keys(catalog).length} English catalog entries and UI references.\n`,
  );

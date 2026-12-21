import { createRequire } from "node:module";
import { readFile, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const web = path.resolve(here, "../../web");
const require = createRequire(path.join(web, "package.json"));
const { build } = await import(require.resolve("vite"));
const buildResult = await build({
  root: web,
  configFile: false,
  publicDir: false,
  logLevel: "warn",
  resolve: {
    alias: [
      {
        find: /^three$/,
        replacement: path.join(web, "node_modules/three/build/three.module.js"),
      },
      {
        find: /^@sparkjsdev\/spark$/,
        replacement: path.join(
          web,
          "node_modules/@sparkjsdev/spark/dist/spark.module.js",
        ),
      },
    ],
  },
  build: {
    write: false,
    lib: {
      entry: path.join(here, "large_view.js"),
      name: "CaptureViewer",
      formats: ["iife"],
    },
  },
});
const script = [buildResult]
  .flat()
  .flatMap((r) => r.output)
  .find((x) => x.type === "chunk").code;
const template = await readFile(path.join(here, "large_view.html"), "utf8");
const licenses = await Promise.all(
  ["three", "@sparkjsdev/spark"].map((name) =>
    readFile(path.join(web, "node_modules", name, "LICENSE"), "utf8"),
  ),
);
const out = process.argv[2];
if (!out) throw Error("Usage: node large_view_build.mjs OUTPUT.html");
await writeFile(
  out,
  template.replace(
    "<!--APP-->",
    () =>
      "<script>" +
      script.replace(/<\/script/gi, "<\\/script") +
      '</script>\n<script type="text/plain">' +
      licenses.join("\n") +
      "</script>",
  ),
);

import * as esbuild from "esbuild";
import { copyFileSync, existsSync, mkdirSync, readdirSync } from "fs";
import { dirname, join } from "path";
import { fileURLToPath } from "url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const isWatch = process.argv.includes("--watch");
const distDir = join(__dirname, "dist");

// Ensure dist/ directory exists
mkdirSync(distDir, { recursive: true });

// Copy static files
console.log("Copying static files...");
copyFileSync(join(__dirname, "src/index.qmd"), join(distDir, "index.qmd"));
copyFileSync(
  join(__dirname, "../pkg/dist/ggsql_wasm_bg.wasm"),
  join(distDir, "ggsql_wasm_bg.wasm"),
);
copyFileSync(
  join(__dirname, "node_modules/vscode-oniguruma/release/onig.wasm"),
  join(distDir, "onig.wasm"),
);
// Vendored copy of the extension's grammar (posit-dev/ggsql-vscode,
// syntaxes/ggsql.tmLanguage.json); refresh it when that file changes.
copyFileSync(
  join(__dirname, "syntaxes/ggsql.tmLanguage.json"),
  join(distDir, "ggsql.tmLanguage.json"),
);
// A browser enumerates no fonts of its own, so the faces have to be served
// alongside the wasm — see `registerDefaultFonts` in the client. Worth stopping
// for: the demo would build and every plot would come out textless.
const fontsDir = join(__dirname, "../pkg/dist/fonts");
if (!existsSync(fontsDir)) {
  console.error(
    `No fonts in ${fontsDir}. Run ggsql-wasm/build-wasm.sh, which puts them there.`,
  );
  process.exit(1);
}
mkdirSync(join(distDir, "fonts"), { recursive: true });
for (const face of readdirSync(fontsDir)) {
  copyFileSync(join(fontsDir, face), join(distDir, "fonts", face));
}

// Build Monaco editor web worker
console.log("Building Monaco editor worker...");
await esbuild.build({
  entryPoints: [
    join(
      __dirname,
      "node_modules/monaco-editor/esm/vs/editor/editor.worker.js",
    ),
  ],
  bundle: true,
  outfile: join(distDir, "editor.worker.js"),
  format: "iife",
});

// Shared build options
const sharedOptions = {
  bundle: true,
  format: "esm",
  platform: "browser",
  target: "es2020",
  sourcemap: true,
  nodePaths: [join(__dirname, "node_modules")],
  loader: {
    ".ttf": "file",
  },
};

// Build playground bundle
const playgroundOptions = {
  ...sharedOptions,
  entryPoints: [join(__dirname, "src/main.ts")],
  outfile: join(distDir, "bundle.js"),
};

// Build quarto integration bundle
const quartoOptions = {
  ...sharedOptions,
  entryPoints: [join(__dirname, "src/quarto/main.ts")],
  outfile: join(distDir, "quarto.js"),
  loader: {
    ...sharedOptions.loader,
    ".css": "css",
  },
};

if (isWatch) {
  console.log("Starting watch mode...");
  const playgroundCtx = await esbuild.context(playgroundOptions);
  const quartoCtx = await esbuild.context(quartoOptions);
  await Promise.all([playgroundCtx.watch(), quartoCtx.watch()]);
  console.log("Watching for changes...");
} else {
  console.log("Building bundles...");
  await Promise.all([
    esbuild.build(playgroundOptions),
    esbuild.build(quartoOptions),
  ]);
  console.log("Build complete!");
}

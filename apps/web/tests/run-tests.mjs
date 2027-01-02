import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { run } from "node:test";
import { spec } from "node:test/reporters";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const webRoot = path.resolve(__dirname, "..");
const require = createRequire(import.meta.url);
const ts = require(path.join(webRoot, "node_modules", "typescript"));

const outDir = path.join(webRoot, ".test-dist");
fs.rmSync(outDir, { recursive: true, force: true });

const filesToCompile = [
  path.join(webRoot, "tests", "frontend.test.ts"),
  path.join(webRoot, "src", "lib", "api.ts"),
  path.join(webRoot, "src", "lib", "utils.ts"),
  path.join(webRoot, "src", "lib", "pipelineCodegen.ts"),
  path.join(webRoot, "src", "lib", "report-export.ts"),
];

const compilerOptions = {
  target: ts.ScriptTarget.ES2022,
  module: ts.ModuleKind.CommonJS,
  moduleResolution: ts.ModuleResolutionKind.Node10,
  esModuleInterop: true,
  skipLibCheck: true,
  outDir,
  rootDir: webRoot,
  baseUrl: webRoot,
  paths: { "@/*": ["src/*"] },
  jsx: ts.JsxEmit.ReactJSX,
};

const program = ts.createProgram(filesToCompile, compilerOptions);
const emitResult = program.emit();
const diagnostics = ts.getPreEmitDiagnostics(program).concat(emitResult.diagnostics);
if (diagnostics.length > 0) {
  for (const diag of diagnostics) {
    const msg = ts.flattenDiagnosticMessageText(diag.messageText, "\n");
    console.error(`[ts] ${msg}`);
  }
  fs.rmSync(outDir, { recursive: true, force: true });
  process.exit(1);
}

// Rewrite `@/` imports in compiled JS to relative paths under .test-dist
function rewriteAliases(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      rewriteAliases(full);
    } else if (entry.name.endsWith(".js")) {
      let code = fs.readFileSync(full, "utf8");
      const relToSrc = path.relative(path.dirname(full), path.join(outDir, "src")).replace(/\\/g, "/");
      const prefix = relToSrc.startsWith(".") ? relToSrc : `./${relToSrc}`;
      code = code.replace(/require\("@\/([^"]+)"\)/g, `require("${prefix}/$1")`);
      fs.writeFileSync(full, code, "utf8");
    }
  }
}

rewriteAliases(outDir);

const testFile = path.join(outDir, "tests", "frontend.test.js");
let hasFailure = false;
const stream = run({ files: [testFile] });
stream.on("test:fail", () => {
  hasFailure = true;
});
stream.compose(spec).pipe(process.stdout);
stream.on("end", () => {
  fs.rmSync(outDir, { recursive: true, force: true });
  if (hasFailure) {
    process.exitCode = 1;
  }
});

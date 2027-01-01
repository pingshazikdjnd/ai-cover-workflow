import { readFileSync, writeFileSync } from "node:fs";

function writePreservingEol(filePath, transform) {
  const raw = readFileSync(filePath, "utf8");
  const eol = raw.includes("\r\n") ? "\r\n" : "\n";
  const normalized = raw.replace(/\r\n/g, "\n");
  let next = transform(normalized);
  if (eol === "\r\n") {
    next = next.replace(/\n/g, "\r\n");
  }
  writeFileSync(filePath, next, "utf8");
}

const pkg = JSON.parse(readFileSync("package.json", "utf8"));
const version = pkg.version?.trim();
if (!version) {
  throw new Error("package.json is missing version");
}

writePreservingEol("pyproject.toml", (norm) => {
  let replaced = false;
  const updated = norm.replace(/^(version\s*=\s*")[^"]+(")/m, (_, p1, p2) => {
    replaced = true;
    return `${p1}${version}${p2}`;
  });
  if (!replaced) {
    throw new Error("Could not find version in pyproject.toml");
  }
  return updated;
});

writePreservingEol("backend/server.py", (norm) => {
  let replaced = false;
  const updated = norm.replace(
    /(app\s*=\s*FastAPI\([^\n]*\bversion\s*=\s*")[^"]+(")/m,
    (_, p1, p2) => {
      replaced = true;
      return `${p1}${version}${p2}`;
    },
  );
  if (!replaced) {
    throw new Error("Could not find FastAPI version in backend/server.py");
  }
  return updated;
});

console.log(`Synced version ${version} to pyproject.toml and backend/server.py.`);

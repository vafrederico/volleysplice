// Opt-in for trusted local worktrees. A directory rename gives each run exclusive
// use of an install, including writable tool caches, without linking worktrees.
import { execFileSync, execSync } from "node:child_process";
import { createHash } from "node:crypto";
import { lstatSync, mkdirSync, readFileSync, renameSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const present = (path) => lstatSync(path, { throwIfNoEntry: false });

export function installKey(project, npmVersion) {
  const hash = createHash("sha256");
  hash.update(
    JSON.stringify([
      process.platform,
      process.arch,
      process.version,
      npmVersion,
    ]),
  );
  for (const file of ["package.json", "package-lock.json", ".npmrc"]) {
    const path = resolve(project, file);
    if (file === ".npmrc" && !present(path)) continue;
    hash.update(file).update("\0").update(readFileSync(path)).update("\0");
  }
  return hash.digest("hex");
}

export function withInstall(project, cache, npm, run) {
  const modules = resolve(project, "node_modules");
  if (present(modules))
    throw new Error("Existing node_modules. Use npm run directly.");
  const key = installKey(project, npm(["--version"], "pipe").trim());
  const saved = resolve(cache, key);
  mkdirSync(cache, { recursive: true });
  let reused = false;
  try {
    renameSync(saved, modules);
    reused = true;
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
  }
  if (reused) {
    if (!lstatSync(modules).isDirectory())
      throw new Error("Expected a cached directory");
    npm(["ls", "--all", "--silent"], "ignore");
  } else {
    npm(["ci", "--prefer-offline", "--no-audit", "--no-fund"], "inherit");
  }
  console.log(
    reused ? "Reused local dependencies" : "Installed local dependencies",
  );
  run();
  // Keep failed or concurrent installs local for inspection. Never delete a tree.
  if (!present(saved)) {
    try {
      renameSync(modules, saved);
    } catch (error) {
      console.warn("Leaving node_modules in this checkout:", error.message);
    }
  }
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const [, , target, script] = process.argv;
  if (
    process.env.CI ||
    !["root", "prod"].includes(target) ||
    !/^(build|check|test:[a-z0-9-]+)$/.test(script)
  ) {
    throw new Error(
      "Local usage: node scripts/worktree-web.mjs root|prod build|check|test:name",
    );
  }
  const root = resolve(import.meta.dirname, "..");
  const project = target === "prod" ? resolve(root, "prod") : root;
  const common = execFileSync(
    "git",
    ["rev-parse", "--path-format=absolute", "--git-common-dir"],
    { cwd: project, encoding: "utf8" },
  ).trim();
  // All arguments are fixed below or validated by the script allowlist above.
  const npmAt = (cwd) => (args, stdio) =>
    execSync(`npm ${args.join(" ")}`, {
      cwd,
      stdio,
      encoding: "utf8",
    });
  const check = () => npmAt(project)(["run", script], "inherit");
  const cache = resolve(common, "web-dependencies");
  const run = () =>
    withInstall(project, resolve(cache, target), npmAt(project), check);
  // The root suite also launches production test scripts with their own dependencies.
  if (target === "root" && script === "test:web") {
    const prod = resolve(root, "prod");
    if (present(resolve(root, "node_modules"))) {
      throw new Error("Existing node_modules. Use npm run directly.");
    }
    withInstall(prod, resolve(cache, "prod"), npmAt(prod), run);
  } else {
    run();
  }
}

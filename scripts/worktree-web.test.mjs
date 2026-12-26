import assert from "node:assert/strict";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { installKey, withInstall } from "./worktree-web.mjs";

function fixture(t) {
  const dir = mkdtempSync(join(tmpdir(), "worktree-web-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const cache = join(dir, "cache");
  const modules = join(dir, "node_modules");
  const calls = [];
  for (const file of ["package.json", "package-lock.json"]) {
    writeFileSync(join(dir, file), "{}");
  }
  function npm([command]) {
    calls.push(command);
    if (command === "ci") mkdirSync(modules);
    if (command === "--version") return "11";
  }
  return { dir, cache, modules, calls, npm };
}

test("first run installs, next run checks and exclusively borrows the directory", (t) => {
  const { dir, cache, modules, calls, npm } = fixture(t);
  const key = installKey(dir, "11");
  const check = () => {
    assert.ok(existsSync(modules));
    assert.ok(!existsSync(join(cache, key)));
  };
  withInstall(dir, cache, npm, check);
  withInstall(dir, cache, npm, check);
  assert.deepEqual(calls, ["--version", "ci", "--version", "ls"]);
  assert.ok(!existsSync(modules));
  assert.notEqual(key, installKey(dir, "12"));
  for (const file of ["package.json", "package-lock.json", ".npmrc"]) {
    const before = installKey(dir, "11");
    writeFileSync(join(dir, file), "changed");
    assert.notEqual(before, installKey(dir, "11"));
  }
});

test("failed validation leaves the tree local and prevents execution or overwrite", (t) => {
  const { dir, cache, modules, npm } = fixture(t);
  withInstall(dir, cache, npm, () => {});
  const invalid = (args) => {
    if (args[0] === "ls") throw new Error("invalid install");
    return npm(args);
  };
  assert.throws(
    () => withInstall(dir, cache, invalid, assert.fail),
    /invalid install/,
  );
  assert.ok(existsSync(modules));
  assert.throws(() => withInstall(dir, cache, npm, assert.fail), /Existing/);
});

test("a second checkout can finish first without replacing its cached install", (t) => {
  const { dir, cache, modules, npm } = fixture(t);
  const saved = join(cache, installKey(dir, "11"));
  withInstall(dir, cache, npm, () => {
    mkdirSync(saved);
    writeFileSync(join(saved, "other"), "other");
  });
  assert.ok(existsSync(join(saved, "other")));
  assert.ok(existsSync(modules));
});

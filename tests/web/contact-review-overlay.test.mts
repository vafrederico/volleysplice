import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { runInNewContext } from "node:vm";

const script = readFileSync(
  new URL("../../analysis/contact_review_ui/overlays.js", import.meta.url),
  "utf8",
);

function roster(shared = false) {
  const fields = {
    actor: { value: "A" },
    guideModel: { value: shared ? "Two" : "two-max" },
  };
  const scope = {
    $: (id: keyof typeof fields) => fields[id],
    source: shared
      ? {}
      : { runs: { One: { effort: "max" }, Two: { effort: "max" } } },
    current: { proposals: { One: { actor: "A" }, Two: { actor: "B" } } },
    modelsFor: () => ["One", "Two"],
    video: { paused: true },
  };
  const api = runInNewContext(
    script +
      `
    pinned = true;
    guides = () => ({ 12: {} });
    paint = () => {};
    ({ guideSelection, hoverGuide, leaveGuide });
  `,
    scope,
  );
  return { ...api, fields, current: scope.current };
}

for (const shared of [false, true]) {
  test(`pinned roster follows the selected vote and restores it after hover (shared=${shared})`, () => {
    const ui = roster(shared);
    assert.equal(ui.guideSelection().actor, "B");
    assert.equal(ui.guideSelection().run, shared ? "Roster guide" : "two-max");
    ui.hoverGuide("One");
    assert.equal(ui.guideSelection().actor, "A");
    ui.leaveGuide("One");
    assert.equal(ui.guideSelection().actor, "B");
    assert.equal(ui.fields.actor.value, "A");
    ui.fields.guideModel.value = "editor";
    assert.equal(ui.guideSelection().actor, "A");
  });
}

test("missing calls and geometry-only runs never borrow a draft highlight", () => {
  const ui = roster();
  Reflect.deleteProperty(ui.current.proposals, "Two");
  assert.equal(ui.guideSelection().actor, undefined);
  assert.equal(ui.guideSelection().missing, "No proposal");
  ui.fields.guideModel.value = "two-medium";
  assert.equal(ui.guideSelection().actor, undefined);
  assert.equal(ui.guideSelection().missing, "Boxes only");
});

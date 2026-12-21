// Roster references use their own still. Only human boxes for the exact frame
// can appear on the moving video. Contact-only runs share an estimated guide.
let pinned = false,
  drawing = false,
  hoverModel = null,
  reference = null,
  drag = null;
function guides() {
  return data.guides?.[source.index] || {};
}
function liveBoxes(f) {
  return (data.boxes || []).filter(
    (r) => r.sourceIndex === source.index && r.frame === f,
  );
}
function resetOverlay() {
  pinned = drawing = false;
  hoverModel = reference = drag = null;
  $("still").hidden =
    $("badge").hidden =
    $("guideTools").hidden =
    $("boxTools").hidden =
      true;
  $("overlay").classList.remove("drawing");
  $("guide").setAttribute("aria-pressed", "false");
  $("draw").setAttribute("aria-pressed", "false");
  $("overlay").width = source.width || video.videoWidth;
  $("overlay").height = source.height || video.videoHeight;
  $("draw").disabled = !(source.width && source.height);
  $("target").replaceChildren();
  for (const [id, name] of Object.entries(source.roster))
    option("target", id + " · " + name, id);
  option("target", "Ball", "@ball");
  const first = Object.values(guides())[0];
  $("guide").disabled = !first;
  $("guideModel").replaceChildren();
  if (!first) return;
  const models = modelsFor(current);
  const choices = models.map(guideChoice);
  for (const name of models) {
    const id = guideChoice(name);
    const call = current.proposals[name];
    const player = call ? call.actor || "Unknown player" : "No proposal";
    option("guideModel", id + " · " + player, id);
  }
  option("guideModel", "Your call", "editor");
  for (const run of Object.keys(first.boxes)) {
    if (run !== "Roster guide" && !choices.includes(run))
      option("guideModel", run + " · Boxes only", run);
  }
  const preferred = models.find((m) => current.proposals[m]?.actor);
  $("guideModel").value = preferred ? guideChoice(preferred) : "editor";
}
function guideRun(name) {
  const run = source.runs?.[name];
  return run
    ? name.split(" ")[0].toLowerCase() + "-" + run.effort
    : "Roster guide";
}
// On shared stills, several different proposals use the same geometry.
function guideChoice(name) {
  return guideRun(name) === "Roster guide" ? name : guideRun(name);
}
function guideSelection() {
  const selection = $("guideModel").value;
  const model =
    hoverModel || modelsFor(current).find((m) => guideChoice(m) === selection);
  if (model) {
    const proposal = current.proposals[model];
    return {
      run: guideRun(model),
      label: model,
      actor: proposal?.actor,
      missing: proposal ? "Unknown player" : "No proposal",
    };
  }
  if (selection === "editor") {
    return {
      run: guideRun(modelsFor(current)[0]),
      label: "Your call",
      actor: $("actor").value,
      missing: "Unknown player",
    };
  }
  return { run: selection, label: selection, missing: "Boxes only" };
}
function nearestFrame(f) {
  const frames = Object.keys(guides()).map(Number);
  return frames.sort((a, b) => Math.abs(a - f) - Math.abs(b - f))[0];
}
function paintBox(ctx, rect, label, color, used) {
  const [x, y, r, b] = rect,
    scale = source.width / 960;
  ctx.strokeStyle = color;
  ctx.lineWidth = 2 * scale;
  ctx.strokeRect(x, y, r - x, b - y);
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc((x + r) / 2, (y + b) / 2, 2.5 * scale, 0, Math.PI * 2);
  ctx.fill();
  ctx.font = "bold " + 17 * scale + "px Inter, sans-serif";
  const width = ctx.measureText(label).width + 12 * scale,
    h = 24 * scale;
  const left = Math.max(0, Math.min(source.width - width, (x + r - width) / 2));
  let top = Math.max(0, y - h);
  while (
    top >= h &&
    used.some(
      ([u, v, w]) => u < left + width && left < u + w && Math.abs(top - v) < h,
    )
  )
    top -= h;
  used.push([left, top, width]);
  if (top + h < y) {
    ctx.beginPath();
    ctx.moveTo(left + width / 2, top + h);
    ctx.lineTo((x + r) / 2, y);
    ctx.stroke();
  }
  ctx.fillRect(left, top, width, h);
  ctx.fillStyle = "#111";
  ctx.fillText(label, left + 6 * scale, top + 18 * scale);
}
function paint() {
  if (!current) return;
  const f = +$("timeline").value,
    canvas = $("overlay"),
    ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const used = [],
    preview = (pinned || hoverModel) && !drawing;
  const boxes = liveBoxes(f).filter((r) => r.boxXYXY);
  $("removeBox").disabled = !boxes.some((r) => r.target === $("target").value);
  text("boxCount", boxes.length ? boxes.length + " drawn · f " + f : "");
  $("badge").hidden = !preview && !drawing && !boxes.length;
  $("still").hidden = !preview;
  if (preview) {
    const ref = reference ?? nearestFrame(f),
      guide = guides()[ref];
    if (!guide) return;
    const { run, label, actor, missing } = guideSelection();
    const map = guide.boxes[run] || guide.boxes["Roster guide"] || {};
    const url = "/still/" + current.source + "/" + ref;
    if ($("still").getAttribute("src") !== url) $("still").src = url;
    const tag = guide.boxes["Roster guide"] ? "Shared roster" : "Survey boxes";
    const player = !actor ? missing : map[actor] ? actor : actor + " unlocated";
    text(
      "badge",
      [
        label,
        player,
        tag,
        "Reference f " + ref,
        time(ref, source.fps, true),
      ].join(" · "),
    );
    for (const [target, rect] of Object.entries(map))
      paintBox(
        ctx,
        rect,
        target === "@ball" ? "Ball" : target,
        target === actor ? "#c6f24e" : "#fff",
        used,
      );
  } else {
    text(
      "badge",
      drawing
        ? "Drag to draw · " +
            $("target").selectedOptions[0].textContent +
            " · f " +
            f
        : "Your boxes · f " + f,
    );
    for (const box of boxes)
      paintBox(
        ctx,
        box.boxXYXY,
        box.target === "@ball" ? "Ball" : box.target,
        "#c6f24e",
        used,
      );
    if (drag) paintBox(ctx, drag.rect, "New", "#fff", used);
  }
}
function hoverGuide(model) {
  if (drawing || !video.paused || !Object.keys(guides()).length) return;
  hoverModel = model;
  paint();
}
function leaveGuide(model) {
  if (hoverModel !== model) return;
  hoverModel = null;
  paint();
}
function closeGuide() {
  hoverModel = null;
  pinned = false;
  reference = null;
  $("guideTools").hidden = true;
  $("guide").setAttribute("aria-pressed", "false");
  paint();
}
function stopDrawing() {
  drawing = false;
  drag = null;
  $("overlay").classList.remove("drawing");
  $("boxTools").hidden = true;
  $("draw").setAttribute("aria-pressed", "false");
  paint();
}
function moveReference(step) {
  const frames = Object.keys(guides())
    .map(Number)
    .sort((a, b) => a - b);
  if (!frames.length) return;
  if (!pinned) $("guide").click();
  reference =
    frames[(frames.indexOf(reference) + step + frames.length) % frames.length];
  paint();
}
async function writeBox(key, f, target, box) {
  const src = data.sources[key];
  const i = data.boxes.findIndex(
    (r) => r.sourceIndex === src.index && r.frame === f && r.target === target,
  );
  const old = data.boxes[i];
  const result = await fetch("/box", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      source: key,
      frame: f,
      target,
      boxXYXY: box,
      revision: old?.revision || 0,
    }),
  });
  const state = await result.json();
  if (!result.ok) throw Error(state.error);
  if (i < 0) data.boxes.push(state);
  else data.boxes[i] = state;
  return old?.boxXYXY || null;
}
async function saveBox(box) {
  if (busy || !drawing) return;
  const f = +$("timeline").value,
    target = $("target").value,
    key = current.source;
  busy = true;
  try {
    const old = await writeBox(key, f, target, box);
    undoStack.push({ box: true, key, f, target, old, id: current.id });
    $("undo").disabled = false;
    message(
      (box ? "Saved" : "Removed") + " box on frame " + f + " · Z to undo",
    );
    paint();
  } catch (e) {
    message("Box not saved. " + e.message, true);
  } finally {
    busy = false;
  }
}
function setupOverlays() {
  $("guide").onclick = () => {
    if (pinned) {
      closeGuide();
      return;
    }
    video.pause();
    stopDrawing();
    pinned = true;
    if (hoverModel) $("guideModel").value = guideChoice(hoverModel);
    hoverModel = null;
    reference = nearestFrame(+$("timeline").value);
    $("guideTools").hidden = false;
    $("guide").setAttribute("aria-pressed", "true");
    paint();
  };
  $("earlier").onclick = () => moveReference(-1);
  $("later").onclick = () => moveReference(1);
  $("draw").onclick = () => {
    if (drawing) {
      stopDrawing();
      return;
    }
    video.pause();
    closeGuide();
    drawing = true;
    $("target").value = $("actor").value || Object.keys(source.roster)[0];
    $("overlay").classList.add("drawing");
    $("boxTools").hidden = false;
    $("draw").setAttribute("aria-pressed", "true");
    paint();
  };
  for (const id of ["target", "guideModel"])
    $(id).onchange = () => {
      if (id === "guideModel") hoverModel = null;
      $(id).blur();
      paint();
    };
  $("removeBox").onclick = () => saveBox(null);
  $("exportBoxes").onclick = () => (location.href = "/export-boxes");
  const canvas = $("overlay");
  function pixel(e) {
    const rect = canvas.getBoundingClientRect();
    return [
      Math.round(
        source.width *
          Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)),
      ),
      Math.round(
        source.height *
          Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height)),
      ),
    ];
  }
  canvas.onpointerdown = (e) => {
    if (!drawing || busy || video.seeking || !video.paused || e.button !== 0)
      return;
    e.preventDefault();
    canvas.setPointerCapture(e.pointerId);
    const [x, y] = pixel(e);
    drag = { x, y, rect: [x, y, x, y] };
  };
  canvas.onpointermove = (e) => {
    if (!drag) return;
    const [x, y] = pixel(e);
    drag.rect = [
      Math.min(x, drag.x),
      Math.min(y, drag.y),
      Math.max(x, drag.x),
      Math.max(y, drag.y),
    ];
    paint();
  };
  canvas.onpointerup = (e) => {
    if (!drag) return;
    canvas.onpointermove(e);
    const rect = drag.rect;
    drag = null;
    if (rect[2] - rect[0] >= 2 && rect[3] - rect[1] >= 2) saveBox(rect);
    else paint();
  };
  canvas.onpointercancel = () => {
    drag = null;
    paint();
  };
}

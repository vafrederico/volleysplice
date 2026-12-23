const $ = (id) => document.getElementById(id);
const video = document.querySelector("video"),
  dialog = document.querySelector("dialog");
const text = (id, value) => ($(id).textContent = value);
const option = (id, name, value = name) => $(id).add(new Option(name, value));
const pretty = (x) =>
  ({
    freeball: "Free ball",
    onehand: "One hand",
    hands: "Overhead",
    bump: "Forearm",
    receive: "Reception",
  })[x] || x[0].toUpperCase() + x.slice(1);
const esc = (s) =>
  String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
const pad = (x) => String(x).padStart(2, "0");
function time(frame, fps, detail = false) {
  const s = frame / fps;
  return (
    pad(Math.floor(s / 60)) +
    ":" +
    pad(Math.floor(s) % 60) +
    (detail
      ? "." + String(Math.floor(((frame % fps) * 1000) / fps)).padStart(3, "0")
      : "")
  );
}
let data,
  items,
  states,
  queue = [],
  current,
  source,
  adding = false,
  busy = false,
  speed = 0.5,
  loop = true,
  anchor = 0;
const undoStack = [];
// A review link may prioritize existing items, without changing the dataset,
// decision history, available neighbors or the denominator in Results.
const priorityIds = new Map();
const decision = (item) => item.reviewedTouch || states[item.id]?.decision;
const phase = (item) =>
  !decision(item)
    ? "pending"
    : decision(item).status === "flagged"
      ? "flagged"
      : "done";
const scoped = (item) =>
  $("source").value
    ? item.source === $("source").value
    : !data.sources[item.source].alternate;
function modelsFor(item) {
  const src = data.sources[item.source];
  const names = src.runs ? Object.keys(src.runs) : data.models;
  return names.filter(
    (m) => !src.coverage?.[m] || src.coverage[m].includes(item.rally),
  );
}
const activeFrame = (item) => decision(item)?.frame ?? item.frame;
const proposals = (item) => Object.values(item.proposals);
const summary = (item) =>
  [...new Set(proposals(item).map((p) => pretty(p.action)))].join(" / ") ||
  (decision(item)?.action ? pretty(decision(item).action) : "Check footage");
const sameRally = (item) =>
  item.source === current.source && item.rally === current.rally;
const byTime = (a, b) =>
  a.source.localeCompare(b.source) ||
  a.rally - b.rally ||
  activeFrame(a) - activeFrame(b);
function message(s, error = false) {
  text("message", s);
  $("message").classList.toggle("error", error);
}
function all() {
  const result = Object.values(items);
  for (const [id, state] of Object.entries(states)) {
    if (!id.includes("~") || !state.decision) continue;
    const base = items[id.split("~")[0]];
    result.push({
      ...base,
      id,
      frame: state.decision.frame ?? base.frame,
      proposals: {},
      score: 0,
      reasons: ["Added touch"],
    });
  }
  return result;
}
function patterns(item) {
  const result = [];
  for (const field of ["actor", "action", "technique"]) {
    const values = [
      ...new Set(proposals(item).map((p) => p[field] || "?")),
    ].sort();
    if (values.length < 2) continue;
    result.push(
      field === "actor"
        ? data.sources[item.source].name + " · " + values.join(" / ")
        : values.map(pretty).join(" / "),
    );
  }
  return result;
}
function updateReasons(scope) {
  const previous = $("reason").value;
  $("reason").replaceChildren(new Option("All reasons", ""));
  for (const [title, values] of [
    ["Reason", scope.flatMap((x) => x.reasons)],
    ["Recurring disagreements", scope.flatMap(patterns)],
  ]) {
    const counts = new Map();
    for (const value of values) counts.set(value, (counts.get(value) || 0) + 1);
    const group = document.createElement("optgroup");
    group.label = title;
    for (const [value, n] of [...counts].sort((a, b) => b[1] - a[1])) {
      if (n >= 2 || title === "Reason" || previous === value)
        group.append(new Option(value + " (" + n + ")", value));
    }
    $("reason").append(group);
  }
  if (previous && ![...$("reason").options].some((o) => o.value === previous))
    option("reason", previous + " (0)", previous);
  $("reason").value = previous;
}
function refresh(prefer, fallback = 0) {
  const scope = all().filter(scoped),
    done = scope.filter((i) => phase(i) === "done").length;
  document.querySelector("#progress span").textContent =
    done + " / " + scope.length + " decided";
  const bar = document.querySelector("progress");
  bar.max = scope.length || 1;
  bar.value = done;
  const eligible = scope.filter(
    (i) => $("status").value === "all" || phase(i) === $("status").value,
  );
  updateReasons(eligible);
  const reason = $("reason").value;
  queue = eligible.filter(
    (i) =>
      !reason || i.reasons.includes(reason) || patterns(i).includes(reason),
  );
  const sort = $("order").value;
  const rank = (item) => priorityIds.get(item.id) ?? priorityIds.size;
  queue.sort((a, b) => {
    if (sort === "time") return byTime(a, b);
    if (sort === "priorityList" && rank(a) !== rank(b)) return rank(a) - rank(b);
    return b.score - a.score || byTime(a, b);
  });
  const listed = queue.filter((item) => priorityIds.has(item.id)).length;
  text("count", sort === "priorityList"
    ? listed + " priority · " + queue.length + " total"
    : queue.length + " items");
  $("list").innerHTML = queue
    .map((x, i) => {
      const src = data.sources[x.source];
      return (
        '<div class="item" role="option" data-i="' +
        i +
        '"><div class="row"><b>' +
        esc(src.shortName || src.name) +
        (src.unit === "Clip" ? " · C" : " · R") +
        x.rally +
        "</b><time>" +
        time(activeFrame(x), src.fps) +
        "</time></div><em>" +
        summary(x) +
        '</em><div class="row"><small class="' +
        (x.score >= 35 ? "risk" : "") +
        '">' +
        (sort === "priorityList" && priorityIds.has(x.id)
          ? "Priority " + (rank(x) + 1) + " · " : "") +
        (x.reasons[0] || "Agreement") +
        (x.reasons.length > 1 ? " +" + (x.reasons.length - 1) : "") +
        "</small><span>" +
        (decision(x)?.status ||
          proposals(x).length + "/" + modelsFor(x).length) +
        "</span></div></div>"
      );
    })
    .join("");
  const i = queue.findIndex((x) => x.id === prefer);
  select(i < 0 ? Math.min(fallback, queue.length - 1) : i);
}
function select(i) {
  if (busy) return;
  adding = false;
  video.pause();
  current = queue[i];
  message("");
  $("empty").hidden = !!current;
  video.hidden = !current;
  $("panel").inert = $("stage").inert = !current;
  $("panel").style.opacity = current ? "1" : ".3";
  $("prev").disabled = i <= 0;
  $("next").disabled = i >= queue.length - 1;
  for (const node of document.querySelectorAll("[aria-selected=true]"))
    node.removeAttribute("aria-selected");
  if (!current) {
    $("timing").hidden = true;
    text("title", "No contacts in this view");
    text("position", "");
    text("clock", "");
    text("frame", "");
    $("context").replaceChildren();
    $("ticks").replaceChildren();
    $("panel").hidden = true;
    return;
  }
  $("panel").hidden = false;
  const row = $("list").children[i];
  row.setAttribute("aria-selected", "true");
  const list = $("list");
  const y = row.getBoundingClientRect().top - list.getBoundingClientRect().top;
  if (y < 0 || y + row.offsetHeight > list.clientHeight)
    list.scrollTop += y - 8;
  source = data.sources[current.source];
  resetOverlay();
  text(
    "title",
    source.name + "  /  " + (source.unit || "Rally") + " " + current.rally,
  );
  text("effort", source.effortLabel || "Max effort");
  text("position", i + 1 + " of " + queue.length);
  text("reasons", current.reasons.join("  ·  ") || "All models agree");
  const [a, b] = source.rallies[current.rally - 1];
  $("number").min = $("timeline").min = Math.max(0, a - 3 * source.fps);
  $("number").max = $("timeline").max = Math.min(
    source.frames - 1,
    b + 3 * source.fps,
  );
  const props = proposals(current);
  drawTiming();
  const different = (field) =>
    new Set(props.map((p) => p[field])).size > 1 ? ' class="diff"' : "";
  $("votes").replaceChildren();
  modelsFor(current).forEach((model, n) => {
    const p = current.proposals[model],
      btn = document.createElement("button");
    btn.className = "vote";
    btn.disabled = !p;
    btn.innerHTML =
      '<div class="row"><b><kbd>' +
      (n + 1) +
      "</kbd> " +
      esc(model) +
      "</b><span>" +
      (p
        ? "f " + p.frame + " ± " + p.uncertaintyFrames + " · " + p.confidence
        : "No proposal") +
      "</span></div>";
    if (p) {
      btn.innerHTML +=
        "<div><span" +
        different("action") +
        ">" +
        pretty(p.action) +
        "</span> · <span" +
        different("technique") +
        ">" +
        pretty(p.technique) +
        "</span></div><small" +
        different("actor") +
        ">" +
        esc(
          p.actor ? p.actor + " · " + source.roster[p.actor] : "Unknown player",
        ) +
        "</small>";
      btn.title =
        "Accept " + model + " · Shift + " + (n + 1) + " to preview and edit";
      btn.onclick = (e) => choose(model, e.shiftKey);
      btn.onmouseenter = () => hoverGuide(model);
      btn.onmouseleave = () => leaveGuide(model);
    }
    $("votes").append(btn);
  });
  $("actor").replaceChildren();
  option("actor", "Unknown player", "");
  for (const [key, name] of Object.entries(source.roster))
    option("actor", key + " · " + name, key);
  const d = decision(current);
  text("saved", d ? pretty(d.status) + (d.model ? " · " + d.model : "") : "");
  $("note").value = d?.note || "";
  text("editorTitle", "Your call");
  $("add").innerHTML = "Add <kbd>+</kbd>";
  $("reject").disabled = $("flag").disabled = false;
  const vote = (k) => {
    const values = props.map((p) => p[k]);
    return values.find(
      (v) => values.filter((u) => u === v).length > values.length / 2,
    );
  };
  fill(
    d?.status === "confirmed"
      ? d
      : {
          actor: vote("actor"),
          action: vote("action"),
          technique: vote("technique"),
          frame: current.frame,
        },
  );
  parts = [readTouch(), ...(d?.additional || [])];
  part = 0;
  renderParts();
  const related = all().filter(sameRally).sort(byTime);
  $("ticks").replaceChildren();
  $("context").replaceChildren();
  for (const x of related) {
    const tick = document.createElement("i");
    tick.style.left =
      (100 * (activeFrame(x) - Number($("timeline").min))) /
        ($("timeline").max - $("timeline").min) +
      "%";
    tick.className =
      x.id === current.id ? "focus" : phase(x) === "done" ? "checked" : "";
    $("ticks").append(tick);
    const btn = document.createElement("button");
    btn.textContent = decision(x)?.action
      ? [decision(x), ...(decision(x).additional || [])]
          .map((t) => pretty(t.action))
          .join(" + ")
      : summary(x);
    if (x.id === current.id) btn.className = "current";
    btn.title = "Open contact · [ / ] for adjacent contacts";
    btn.onclick = () => openItem(x);
    $("context").append(btn);
  }
  const strip = $("context");
  const selected = strip.querySelector(".current");
  strip.scrollLeft =
    selected.getBoundingClientRect().left -
    strip.getBoundingClientRect().left +
    strip.scrollLeft +
    (selected.offsetWidth - strip.clientWidth) / 2;
  if (video.dataset.key !== current.source) {
    video.dataset.key = current.source;
    video.src = "/media/" + current.source;
  }
  video.playbackRate = speed;
  anchor = activeFrame(current);
  seek(anchor);
}
function openItem(item) {
  if (busy || !item) return;
  if (!queue.some((x) => x.id === item.id)) {
    $("status").value = "all";
    $("reason").value = "";
  }
  refresh(item.id);
}
function fill(p) {
  $("actor").value = p.actor || "";
  $("action").value = p.action || "unknown";
  $("technique").value = p.technique || "unknown";
  $("number").value = p.frame;
}
function frame() {
  return Math.floor(video.currentTime * source.fps + 0.001);
}
function drawTiming() {
  $("timing").hidden = !proposals(current).length;
  $("lanes").replaceChildren();
  // Display one second centered on the original proposal group.
  for (const name of modelsFor(current)) {
    const p = current.proposals[name];
    const lane = document.createElement("div");
    const offset = p ? p.frame - current.frame : 0;
    lane.innerHTML =
      "<span>" +
      esc(name) +
      "</span><div></div><span>" +
      (p ? (offset > 0 ? "+" : "") + offset + " f" : "—") +
      "</span>";
    if (p) {
      const plot = lane.children[1];
      const center = 50 + (100 * offset) / source.fps;
      const radius = (100 * p.uncertaintyFrames) / source.fps;
      plot.innerHTML = "<i></i><b></b>";
      plot.firstChild.style.left = center - radius + "%";
      plot.firstChild.style.width = 2 * radius + "%";
      plot.lastChild.style.left = center + "%";
      plot.title = "Frame " + p.frame + " ± " + p.uncertaintyFrames;
    }
    $("lanes").append(lane);
  }
}
function show(f) {
  $("lanes").style.setProperty(
    "--cursor",
    50 + (100 * (f - current.frame)) / source.fps + "%",
  );
  $("timeline").value = f;
  text("clock", time(f, source.fps, true));
  text("frame", "Frame " + f + " · " + source.fps + " fps");
  paint();
}
function seek(f) {
  if (!current) return;
  if (hoverModel || pinned) closeGuide();
  drag = null;
  video.pause();
  const target = Math.max(
    +$("timeline").min,
    Math.min(+$("timeline").max, Math.round(f)),
  );
  video.currentTime = (target + 0.25) / source.fps;
  show(target);
}
function play() {
  closeGuide();
  stopDrawing();
  video.playbackRate = speed;
  video.play().catch((e) => {
    if (e.name !== "AbortError")
      message("Could not play the recording. Try replay.", true);
  });
}
function replay() {
  seek(anchor - source.fps * 1.15);
  play();
}
function animate() {
  if (!video.paused && current) {
    const f = frame();
    if (f >= Math.min(+$("timeline").max, anchor + source.fps * 1.15) && loop)
      replay();
    else if (f >= +$("timeline").max) seek(+$("timeline").max);
    else show(f);
  }
  requestAnimationFrame(animate);
}
function choose(model, preview) {
  const p = current.proposals[model];
  if (!p || adding || busy) return;
  if (preview || parts.length > 1) {
    $("guideModel").value = guideChoice(model);
    fill(p);
    parts[part] = readTouch();
    renderParts();
    anchor = p.frame;
    seek(p.frame);
    message("Editing " + model + "’s proposal. Enter saves your changes.");
    return;
  }
  save({ status: "confirmed", model });
}
async function post(id, value) {
  const res = await fetch("/decision", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      id,
      revision: states[id]?.revision || 0,
      decision: value,
    }),
  });
  const state = await res.json();
  if (!res.ok) throw Error(state.error);
  states[id] = state;
}
async function save(value) {
  if (busy || !current || (adding && value.status !== "confirmed")) return;
  busy = true;
  video.pause();
  const base = current.id.split("~")[0],
    id = adding
      ? base + "~" + crypto.randomUUID().replaceAll("-", "")
      : current.id;
  const old = states[id]?.decision || null;
  const index = queue.indexOf(current);
  const target = adding ? current : queue[index + 1] || queue[index - 1];
  try {
    await post(id, { ...value, note: $("note").value });
    undoStack.push({ id, old });
    $("undo").disabled = false;
    busy = false;
    document.activeElement.blur();
    refresh(target?.id, index);
    message(
      (id !== base ? "Manual contact · " : "") +
        pretty(value.status) +
        " saved locally · Z to undo",
    );
  } catch (e) {
    message("Not saved. " + e.message, true);
  } finally {
    busy = false;
  }
}
$("undo").onclick = async () => {
  if (busy || !undoStack.length) return;
  const { id, old } = undoStack.at(-1);
  busy = true;
  try {
    const last = undoStack.at(-1);
    if (last.box) await writeBox(last.key, last.f, last.target, old);
    else await post(id, old);
    undoStack.pop();
    busy = false;
    $("undo").disabled = !undoStack.length;
    if (last.box) {
      if (
        current?.source === last.key &&
        last.f >= +$("timeline").min &&
        last.f <= +$("timeline").max
      )
        seek(last.f);
      message("Box change undone");
      return;
    }
    const key = id.includes("~") && !old ? id.split("~")[0] : id;
    const item = all().find((x) => x.id === key);
    if (!scoped(item)) $("source").value = item.source;
    openItem(item);
    message("Decision undone");
  } catch (e) {
    message("Undo failed. " + e.message, true);
  } finally {
    busy = false;
  }
};
let parts = [],
  part = 0;
function readTouch() {
  return {
    frame: +$("number").value,
    actor: $("actor").value || null,
    action: $("action").value,
    technique: $("technique").value,
  };
}
function renderParts() {
  $("parts").replaceChildren();
  const multi = parts.length > 1;
  $("parts").hidden = $("discardPart").hidden = !multi;
  $("save").innerHTML =
    (multi ? "Save " + parts.length + " touches" : "Save decision") +
    " <kbd>Enter</kbd>";
  $("split").innerHTML =
    (multi ? "Another touch" : "Split touch") + " <kbd>C</kbd>";
  for (const [i, touch] of parts.entries()) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent =
      i + 1 + " · " + pretty(touch.action) + " · " + touch.frame;
    btn.title = "Edit touch · Tab between touches with /";
    if (i === part) btn.className = "current";
    btn.onclick = () => switchPart(i);
    $("parts").append(btn);
  }
}
function switchPart(index) {
  if (!$("number").reportValidity()) return;
  parts[part] = readTouch();
  part = index;
  fill(parts[part]);
  anchor = parts[part].frame;
  seek(anchor);
  renderParts();
}
$("split").onclick = () => {
  if (!$("number").reportValidity()) return;
  video.pause();
  const props = proposals(current);
  const attack = props.find((p) => p.action === "attack");
  const block = props.find((p) => p.action === "block");
  if (
    !adding &&
    parts.length === 1 &&
    attack &&
    block &&
    $("action").value === "unknown" &&
    !decision(current)
  ) {
    fill(attack);
  }
  const first = readTouch();
  const action =
    first.action === "attack"
      ? "block"
      : first.action === "block"
        ? "attack"
        : "unknown";
  let suggestion =
    action === "block" ? block : action === "attack" ? attack : null;
  const reversed =
    suggestion &&
    !adding &&
    parts.length === 1 &&
    (action === "block"
      ? suggestion.frame < first.frame
      : suggestion.frame > first.frame);
  if (reversed) suggestion = { ...suggestion, frame: first.frame };
  parts.push(
    suggestion && !adding && parts.length === 1
      ? suggestion
      : {
          actor: null,
          frame: +$("timeline").value,
          action,
          technique: "unknown",
        },
  );
  switchPart(parts.length - 1);
  message(
    reversed
      ? "Proposed block precedes the swing. Both drafts start on one frame. Check timing before saving."
      : "Edit each touch separately. / switches touches. Enter saves them together.",
  );
};
$("discardPart").onclick = () => {
  if (parts.length <= 1) return;
  parts.splice(part, 1);
  part = Math.max(0, part - 1);
  fill(parts[part]);
  anchor = parts[part].frame;
  seek(anchor);
  renderParts();
};
$("editor").onsubmit = (e) => {
  e.preventDefault();
  parts[part] = readTouch();
  const ordered = parts.slice().sort((a, b) => a.frame - b.frame);
  if (
    ordered.length === 2 &&
    ordered[0].action === "block" &&
    ordered[1].action === "attack" &&
    ordered[0].frame === ordered[1].frame
  )
    ordered.reverse();
  if (
    new Set(
      ordered.map((t) =>
        JSON.stringify([t.frame, t.action, t.actor, t.technique]),
      ),
    ).size !== parts.length
  ) {
    message(
      "Two touches are identical. Edit one or remove the duplicate.",
      true,
    );
    return;
  }
  save({ ...ordered[0], status: "confirmed", additional: ordered.slice(1) });
};
$("add").onclick = () => {
  if (adding) {
    select(queue.indexOf(current));
    return;
  }
  adding = true;
  video.pause();
  text("editorTitle", "Add missing touch");
  text("saved", "");
  text("add", "Cancel");
  $("flag").disabled = $("reject").disabled = true;
  $("note").value = "";
  fill({ frame: +$("timeline").value });
  parts = [readTouch()];
  part = 0;
  renderParts();
  message("Set the new touch’s player, action and technique. Esc cancels.");
};
$("reject").onclick = () => save({ status: "rejected" });
$("flag").onclick = () => save({ status: "flagged" });
$("list").onclick = (e) => {
  const row = e.target.closest(".item");
  if (row) select(+row.dataset.i);
};
$("prev").onclick = () => select(queue.indexOf(current) - 1);
$("next").onclick = () => select(queue.indexOf(current) + 1);
$("use").onclick = () => {
  $("number").value = $("timeline").value;
  anchor = +$("number").value;
  seek(anchor);
  parts[part] = readTouch();
  renderParts();
};
$("number").onchange = () => {
  if ($("number").validity.valid) {
    anchor = +$("number").value;
    seek(anchor);
    parts[part] = readTouch();
    renderParts();
  }
};
$("timeline").oninput = () => seek(+$("timeline").value);
$("timeline").onchange = () => $("timeline").blur();
$("play").onclick = video.onclick = () =>
  video.paused ? play() : video.pause();
video.onplay = () => ($("play").innerHTML = "Pause <kbd>Space</kbd>");
video.onpause = () => ($("play").innerHTML = "Play <kbd>Space</kbd>");
video.onerror = () =>
  message("Recording unavailable. Check the local media file.", true);
$("replay").onclick = replay;
$("sound").onclick = () => {
  video.muted = !video.muted;
  $("sound").setAttribute("aria-pressed", String(!video.muted));
};
$("loop").onclick = () => {
  $("loop").setAttribute("aria-pressed", String((loop = !loop)));
};
$("speed").onclick = () => {
  speed = speed === 0.5 ? 1 : speed === 1 ? 0.25 : 0.5;
  video.playbackRate = speed;
  $("speed").innerHTML = speed + "× <kbd>S</kbd>";
};
$("back").onclick = () => seek(+$("timeline").value - 1);
$("forward").onclick = () => seek(+$("timeline").value + 1);
$("export").onclick = () => (location.href = "/export");

function modal(title, html) {
  video.pause();
  text("heading", title);
  $("contents").innerHTML = html;
  dialog.showModal();
}
$("close").onclick = () => dialog.close();
function reviewedTouches(item) {
  const label = decision(item);
  const touches = [label, ...(label.additional || [])].map((reviewedTouch) => ({
    ...item,
    reviewedTouch,
    proposals: {},
  }));
  // Each model has at most one vote per group. Never credit it for two touches.
  for (const [name, p] of Object.entries(item.proposals)) {
    const sameAction = touches.filter(
      (x) => x.reviewedTouch.action === p.action,
    );
    const pool = sameAction.length ? sameAction : touches;
    const distance = (x) => Math.abs(x.reviewedTouch.frame - p.frame);
    const best = pool.reduce((a, b) => (distance(a) <= distance(b) ? a : b));
    best.proposals[name] = p;
  }
  return touches;
}
$("stats").onclick = () => {
  const rows = all().filter(scoped),
    yes = rows
      .filter((i) => decision(i)?.status === "confirmed")
      .flatMap(reviewedTouches),
    no = rows.filter((i) => decision(i)?.status === "rejected");
  const table = [...new Set(rows.flatMap(modelsFor))]
    .map((m) => {
      const covered = yes.filter((i) => modelsFor(i).includes(m));
      const matches = yes.filter((i) => i.proposals[m]);
      const rate = (field) => {
        const known = matches.filter(
          (i) => decision(i)[field] && decision(i)[field] !== "unknown",
        );
        return known.length
          ? known.filter((i) => decision(i)[field] === i.proposals[m][field])
              .length +
              "/" +
              known.length
          : "—";
      };
      const timing = matches.filter(
        (i) =>
          Math.abs(i.proposals[m].frame - decision(i).frame) <=
          data.sources[i.source].fps * 0.1,
      );
      return (
        "<tr>" +
        [
          esc(m),
          covered.length ? matches.length + "/" + covered.length : "—",
          no.filter((i) => i.proposals[m]).length,
          rate("actor"),
          rate("action"),
          rate("technique"),
          matches.length ? timing.length + "/" + matches.length : "—",
        ]
          .map((x) => "<td>" + x + "</td>")
          .join("") +
        "</tr>"
      );
    })
    .join("");
  modal(
    "Results · " + $("source").selectedOptions[0].textContent,
    "<p>" +
      yes.length +
      " confirmed · " +
      no.length +
      " rejected · " +
      rows.filter((i) => phase(i) === "flagged").length +
      " flagged</p><table><tr><th>Model</th><th>Found</th><th>Rejected</th><th>Player</th><th>Action</th><th>Technique</th><th>±100 ms</th></tr>" +
      table +
      "</table><p>Found counts proposals on confirmed touches within each model’s coverage. Split groups assign each proposal once, preferring matching action then nearest frame. Rejected counts proposals marked no touch. Field scores use found touches with known labels.</p><small>The main queue excludes alternate surveys. Reviewing disagreements first biases these results.</small>",
  );
};
$("help").onclick = () =>
  modal(
    "Keyboard shortcuts",
    "<dl>" +
      [
        ["1 – 5", "Accept the numbered model call including its frame"],
        ["Shift + number", "Preview the call and load it for editing"],
        [
          "H · Y · ; / '",
          "Toggle roster reference · Pick model · Earlier or later still",
        ],
        [
          "W · Y · Delete · E",
          "Draw on paused frame · Target · Delete box · Export boxes",
        ],
        ["C · / · −", "Split touch · Cycle touches · Remove current part"],
        ["Enter · D · F · Z", "Save edited call · No touch · Flag · Undo"],
        ["P · A · T · I · N", "Player · Action · Technique · Frame · Note"],
        ["U · + · Esc", "Use playhead · Add missed touch · Cancel edit"],
        [
          "Space · R · L · S · M",
          "Play or pause · Replay · Loop · Speed · Audio",
        ],
        [", / . · J / K · ← / →", "One frame · 0.1 seconds · One second"],
        ["↑ / ↓ · [ / ]", "Queue · Previous or next touch in rally"],
        ["V · Q · B · O", "Recording · State · Reason · Sort"],
        ["G · X · ?", "Results · Export all decisions · Keys"],
      ]
        .map(([k, v]) => "<dt>" + k + "</dt><dd>" + v + "</dd>")
        .join("") +
      "</dl><small>Disagreements appear in green. The editor starts with a majority per field, or unknown on a tie. Press Escape to leave a field. Exports include flags and rejected proposals.</small>",
  );
const controls = {
  v: "source",
  q: "status",
  b: "reason",
  o: "order",
  p: "actor",
  a: "action",
  t: "technique",
  i: "number",
  n: "note",
};
document.addEventListener("keydown", (e) => {
  if (e.altKey || e.metaKey || e.ctrlKey || busy || dialog.open || !data)
    return;
  const k = /^Digit[1-5]$/.test(e.code)
      ? e.code.slice(-1)
      : e.key.toLowerCase(),
    target = e.target;
  if (target.matches("input:not([type=range]),select")) {
    if (k === "escape" || (k === "enter" && target.matches("select")))
      target.blur();
    return;
  }
  if (
    e.repeat &&
    ![
      ",",
      ".",
      "j",
      "k",
      "arrowright",
      "arrowleft",
      "arrowup",
      "arrowdown",
    ].includes(k)
  )
    return;
  if (k === "enter" && target.matches("button:focus-visible")) return;
  const global = { z: "undo", g: "stats", x: "export", "?": "help" };
  const click = {
    ...global,
    h: "guide",
    w: "draw",
    e: "exportBoxes",
    c: "split",
    "-": "discardPart",
    ";": "earlier",
    "'": "later",
    " ": "play",
    r: "replay",
    m: "sound",
    l: "loop",
    s: "speed",
    ",": "back",
    ".": "forward",
    u: "use",
    d: "reject",
    f: "flag",
    "+": "add",
    "=": "add",
    arrowup: "prev",
    arrowdown: "next",
    enter: "save",
  };
  if (current && k === "escape" && (drawing || pinned || hoverModel)) {
    closeGuide();
    stopDrawing();
    return;
  }
  if (current && k === "delete" && drawing) {
    $("removeBox").click();
    return;
  }
  if (current && k === "/" && parts.length > 1) {
    switchPart((part + 1) % parts.length);
    return;
  }
  if (current && k === "y" && (drawing || pinned)) {
    const node = drawing ? $("target") : $("guideModel");
    node.focus();
    node.showPicker?.();
    return;
  }
  if (controls[k]) {
    const node = $(controls[k]);
    if (!current && node.closest("#panel")) return;
    e.preventDefault();
    node.focus();
    if (node.tagName === "INPUT") node.select();
    else if (node.showPicker) node.showPicker();
  } else if (click[k] && (current || global[k])) {
    e.preventDefault();
    $(click[k]).click();
  } else if (current) {
    if (/^[1-5]$/.test(k) && modelsFor(current)[+k - 1])
      choose(modelsFor(current)[+k - 1], e.shiftKey);
    if (k === "escape") select(queue.indexOf(current));
    if (["j", "k", "arrowleft", "arrowright"].includes(k)) {
      e.preventDefault();
      seek(
        +$("timeline").value +
          (k === "j" || k === "arrowleft" ? -1 : 1) *
            Math.round(
              source.fps * (k.startsWith("arrow") || e.shiftKey ? 1 : 0.1),
            ),
      );
    }
    if (k === "[" || k === "]") {
      const group = all().filter(sameRally).sort(byTime);
      openItem(
        group[
          group.findIndex((x) => x.id === current.id) + (k === "[" ? -1 : 1)
        ],
      );
    }
  }
});
function clearPriority() {
  priorityIds.clear();
  $("order").querySelector('option[value="priorityList"]')?.remove();
}
for (const id of ["source", "status", "order", "reason"])
  $(id).onchange = () => {
    $(id).blur();
    if (id === "source") {
      $("reason").value = "";
      clearPriority();
    }
    refresh();
  };
for (const id of ["actor", "action", "technique"])
  $(id).onchange = () => {
    $(id).blur();
    parts[part] = readTouch();
    renderParts();
    if (id === "actor" && drawing && $("actor").value)
      $("target").value = $("actor").value;
    paint();
  };
document.addEventListener("click", (e) => {
  if (e.target.closest("button")) e.target.closest("button").blur();
});
async function start() {
  const r = await fetch("/data");
  data = await r.json();
  setupOverlays();
  items = data.items;
  states = data.states;
  const surveys = document.createElement("optgroup");
  surveys.label = "Alternate surveys";
  for (const [id, src] of Object.entries(data.sources)) {
    if (src.alternate) surveys.append(new Option(src.name, id));
    else option("source", src.name, id);
  }
  if (surveys.children.length) $("source").append(surveys);
  const selectRecording = () => {
    const params = new URLSearchParams(location.hash.slice(1));
    const key = params.get("source");
    $("source").value = Object.hasOwn(data.sources, key) ? key : "";
    clearPriority();
    for (const id of (params.get("focus") || "").split(",")) {
      if (Object.hasOwn(items, id) && scoped(items[id]) && !priorityIds.has(id))
        priorityIds.set(id, priorityIds.size);
    }
    if (priorityIds.size) {
      option("order", "Priority list", "priorityList");
      $("order").value = "priorityList";
    }
    $("reason").value = "";
    refresh();
  };
  window.addEventListener("hashchange", selectRecording);
  for (const field of ["action", "technique"])
    for (const name of data[field + "s"]) option(field, pretty(name), name);
  selectRecording();
  animate();
}
start().catch((e) => message("Could not open dataset. " + e.message, true));

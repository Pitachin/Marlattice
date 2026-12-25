// Pure drawing: every function takes a frame (or null) and redraws from it.
// Nothing here writes to a frame. Encoding follows design/README.md section 2.

export const COLORS = ["#2563eb", "#d97706", "#059669", "#7c3aed", "#db2777"];
export const ACTIONS = ["Stay", "Up", "Down", "Left", "Right"];
const DELTA = [[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]];
const ARROW = ["·", "↑", "↓", "←", "→"];
const CELL = 48, PAD = 22;
const SVG_NS = "http://www.w3.org/2000/svg";

function el(tag, attrs = {}, text) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

function html(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "style") node.style.cssText = v;
    else node.setAttribute(k, v);
  }
  node.append(...children);
  return node;
}

// Colours follow the order of snapshot.robots, which we assume is
// possible_agents order (open question 2 in design/README.md).
export function robotColor(ids, id) {
  return COLORS[ids.indexOf(id) % COLORS.length];
}

export function shortId(id) {
  return id.replace("robot_", "R");
}

// Why a move was rejected, derived only from the frame data.
export function blockReason(frame, id) {
  const { grid_size: n, obstacles, robots } = frame.snapshot;
  const [dr, dc] = DELTA[frame.last_step.actions[id]];
  const [r, c] = robots[id].position;
  const target = [r + dr, c + dc];
  if (target[0] < 0 || target[1] < 0 || target[0] >= n || target[1] >= n) return "wall";
  if (obstacles.some(([or, oc]) => or === target[0] && oc === target[1])) return "shelf";
  return "robot";
}

// Plain-language list of what happened between the previous frame and this one.
export function tickEvents(frame, previous) {
  if (!frame || !frame.last_step) return [];
  const { robots } = frame.snapshot, last = frame.last_step, events = [];
  for (const id of Object.keys(robots)) {
    if (last.collision_attempt[id])
      events.push({ id, kind: "blocked",
                    text: `${shortId(id)} blocked moving ${ACTIONS[last.actions[id]].toLowerCase()} (${blockReason(frame, id)})` });
    // Rewards cannot tell: with team rewards, robots that arrived earlier also
    // get a positive reward when a teammate arrives.
    if (robots[id].reached_goal && !previous.snapshot.robots[id].reached_goal)
      events.push({ id, kind: "goal", text: `${shortId(id)} reached its goal` });
  }
  if (frame.episode_status === "terminated") events.push({ kind: "end", text: "Every robot reached its goal" });
  if (frame.episode_status === "truncated") events.push({ kind: "end", text: "Time limit reached (max_steps)" });
  return events;
}

export function drawGrid(frame) {
  const { grid_size: n, obstacles, robots } = frame.snapshot;
  const ids = Object.keys(robots);
  const last = frame.last_step;
  const size = PAD + n * CELL;
  const svg = el("svg", { viewBox: `0 0 ${size + 4} ${size + 4}`, role: "img",
                          "aria-label": `Warehouse grid ${n} by ${n}, tick ${frame.snapshot.tick}` });
  const cx = c => PAD + c * CELL + CELL / 2, cy = r => PAD + r * CELL + CELL / 2;

  // Coordinate labels: (row, col), origin top-left, per the env contract.
  for (let i = 0; i < n; i++) {
    svg.append(el("text", { x: cx(i), y: 14, "text-anchor": "middle", "font-size": 10, fill: "#6b7785" }, i));
    svg.append(el("text", { x: 10, y: cy(i) + 3, "text-anchor": "middle", "font-size": 10, fill: "#6b7785" }, i));
  }
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++)
    svg.append(el("rect", { x: PAD + c * CELL, y: PAD + r * CELL, width: CELL, height: CELL,
                            fill: "#fbfcfd", stroke: "#d5dae1" }));
  for (const [r, c] of obstacles)
    svg.append(el("rect", { x: PAD + c * CELL + 2, y: PAD + r * CELL + 2, width: CELL - 4, height: CELL - 4,
                            rx: 3, fill: "#4b5563" }));

  // Goals: dashed square in the robot's colour.
  for (const id of ids) {
    const [r, c] = robots[id].goal, col = robotColor(ids, id);
    svg.append(el("rect", { x: PAD + c * CELL + 5, y: PAD + r * CELL + 5, width: CELL - 10, height: CELL - 10,
                            rx: 4, fill: "none", stroke: col, "stroke-width": 2, "stroke-dasharray": "4 3" }));
    svg.append(el("text", { x: PAD + c * CELL + CELL - 8, y: PAD + r * CELL + 14, "text-anchor": "end",
                            "font-size": 9, "font-weight": 700, fill: col }, "G" + shortId(id).slice(1)));
  }

  // Robots: filled circle; check when done; red ring + intended-move arrow when blocked.
  for (const id of ids) {
    const robot = robots[id], [r, c] = robot.position, col = robotColor(ids, id);
    const blocked = last && last.collision_attempt[id];
    if (blocked) {
      const [dr, dc] = DELTA[last.actions[id]];
      const x0 = cx(c) + dc * 21, y0 = cy(r) + dr * 21, x1 = cx(c) + dc * CELL * 0.8, y1 = cy(r) + dr * CELL * 0.8;
      svg.append(el("line", { x1: x0, y1: y0, x2: x1, y2: y1, stroke: "#dc2626", "stroke-width": 2.5,
                              "stroke-dasharray": "3 2" }));
      svg.append(el("polygon", { fill: "#dc2626", points: [
        [x1 + dc * 6, y1 + dr * 6], [x1 - dr * 5, y1 - dc * 5], [x1 + dr * 5, y1 + dc * 5]
      ].map(p => p.join(",")).join(" ") }));
      svg.append(el("circle", { cx: cx(c), cy: cy(r), r: 19, fill: "none", stroke: "#dc2626", "stroke-width": 3 }));
    }
    svg.append(el("circle", { cx: cx(c), cy: cy(r), r: 15, fill: col }));
    svg.append(el("text", { x: cx(c), y: cy(r) + 4, "text-anchor": "middle", "font-size": 12,
                            "font-weight": 700, fill: "#fff" }, shortId(id)));
    if (robot.reached_goal) {
      svg.append(el("circle", { cx: cx(c) + 12, cy: cy(r) - 12, r: 7, fill: "#059669", stroke: "#fff", "stroke-width": 1.5 }));
      svg.append(el("text", { x: cx(c) + 12, y: cy(r) - 9, "text-anchor": "middle", "font-size": 9,
                              "font-weight": 700, fill: "#fff" }, "✓"));
    }
  }
  return svg;
}

export function renderStage(stage, frame, error) {
  if (frame) stage.replaceChildren(drawGrid(frame));
  else stage.replaceChildren(html("div", { class: "empty-msg" },
    html("b", {}, "No episode loaded"), "Press Reset (R) to start the replay."));
  if (error) stage.append(html("p", { class: "error", role: "alert" }, error));
}

export function renderLegend(container) {
  const swatch = draw => {
    const svg = el("svg", { width: 28, height: 24, viewBox: "0 0 28 24", "aria-hidden": "true" });
    draw(svg);
    return svg;
  };
  const items = [
    [s => s.append(el("rect", { x: 3, y: 1, width: 22, height: 22, rx: 3, fill: "#4b5563" })), "Obstacle (shelf)"],
    [s => s.append(el("circle", { cx: 14, cy: 12, r: 10, fill: COLORS[0] })), "Robot (colour = ID)"],
    [s => s.append(el("rect", { x: 4, y: 2, width: 20, height: 20, rx: 3, fill: "none", stroke: COLORS[0],
                                "stroke-width": 2, "stroke-dasharray": "4 3" })), "Goal of same-colour robot"],
    [s => { s.append(el("circle", { cx: 12, cy: 13, r: 9, fill: COLORS[2] }));
            s.append(el("circle", { cx: 21, cy: 6, r: 5, fill: "#059669", stroke: "#fff" })); }, "Reached goal (stays put)"],
    [s => { s.append(el("circle", { cx: 14, cy: 12, r: 10, fill: "none", stroke: "#dc2626", "stroke-width": 2.5 }));
            s.append(el("circle", { cx: 14, cy: 12, r: 7, fill: COLORS[1] })); }, "Blocked move last tick"],
  ];
  container.replaceChildren(...items.flatMap(([draw, label]) => [swatch(draw), html("span", {}, label)]));
}

export function renderTable(tbody, frame) {
  if (!frame) {
    tbody.replaceChildren(html("tr", {}, html("td", { colspan: 6, class: "note" }, "No episode loaded")));
    return;
  }
  const { robots } = frame.snapshot, ids = Object.keys(robots), last = frame.last_step;
  tbody.replaceChildren(...ids.map(id => {
    const rb = robots[id], blocked = last && last.collision_attempt[id];
    const [label, cls] = rb.reached_goal ? ["done", "st-done"] : blocked ? ["blocked", "st-blocked"] : ["moving", ""];
    return html("tr", { "data-robot": id },
      html("td", {}, html("span", { class: "dot", style: `background:${robotColor(ids, id)}` }), shortId(id)),
      html("td", {}, `(${rb.position.join(",")})`),
      html("td", {}, `(${rb.goal.join(",")})`),
      html("td", {}, html("span", { class: cls }, label)),
      html("td", { title: last ? ACTIONS[last.actions[id]] : "" }, last ? ARROW[last.actions[id]] : "–"),
      html("td", {}, last ? last.rewards[id].toFixed(2) : "–"));
  }));
}

export function renderEvents(list, frame, previous) {
  const events = tickEvents(frame, previous);
  if (!frame) list.replaceChildren(html("li", { class: "note" }, "No episode loaded"));
  else if (!frame.last_step) list.replaceChildren(html("li", { class: "note" }, "Tick 0: episode reset"));
  else if (!events.length) list.replaceChildren(html("li", { class: "note" }, "No collisions or arrivals"));
  else list.replaceChildren(...events.map(e => html("li", { class: `ev-${e.kind}` }, e.text)));
}

export function renderHeader(els, frame) {
  const status = frame ? frame.episode_status : "empty";
  els.badge.className = "badge " + status;
  els.badge.textContent = frame ? status : "no episode";
  els.tick.textContent = frame ? frame.snapshot.tick : "–";
  els.maxSteps.textContent = "/ " + (frame ? frame.max_steps : "–");
  els.bar.style.width = frame ? `${(100 * frame.snapshot.tick) / frame.max_steps}%` : "0";
  if (frame) {
    const robots = Object.values(frame.snapshot.robots);
    els.done.textContent = `${robots.filter(r => r.reached_goal).length} / ${robots.length} at goal`;
  } else {
    els.done.textContent = "";
  }
}

// Control enablement per state (design/README.md, sections 3 and 4).
export function renderControls(els, playback) {
  const { frame, playing } = playback;
  els.btnReset.disabled = !playback.hasRunner;
  els.btnStep.disabled = !playback.canStep;
  els.btnRun.disabled = !playback.canRun;
  els.btnRun.textContent = playing ? "❚❚ Pause" : "▶ Run";
  els.btnRun.title = playing ? "Pause (Space)" : "Run (Space)";
  els.ctrlNote.textContent = !frame
    ? "Only Reset is available until an episode exists."
    : playback.ended ? "Episode over: Step and Run are disabled. Reset starts a new episode."
    : playing ? "Running: Pause to step one tick at a time."
    : "Paused: Step advances exactly one tick. Run plays ticks at the chosen speed.";
}

import { compareText } from "./folio-diff.js";

const topics = [
  { id: 1, title: "Computers in daily life", kind: "Argument", min: 2, max: 12, summary: "Argue a position on computers’ effects in a newspaper letter." },
  { id: 2, title: "Books and censorship", kind: "Argument", min: 1, max: 6, summary: "Defend your position on removing offensive material from libraries." },
  { id: 3, title: "The cyclist", kind: "Source-based response", min: 0, max: 3, summary: "Explain how the setting affects the cyclist, using details from the assigned reading." },
  { id: 4, title: "Winter Hibiscus", kind: "Source-based response", min: 0, max: 3, summary: "Explain Saeng’s decision at the end of the story." },
  { id: 5, title: "A memoir about family", kind: "Source-based response", min: 0, max: 4, summary: "Explain the mood of the memoir using evidence from the text." },
  { id: 6, title: "The mooring mast", kind: "Source-based response", min: 0, max: 4, summary: "Explain what made it difficult for airships to dock at the Empire State Building." },
  { id: 7, title: "A moment of patience", kind: "Narrative", min: 0, max: 30, summary: "Tell a story about an experience that called for patience." },
  { id: 8, title: "A story about laughter", kind: "Narrative", min: 0, max: 60, summary: "Tell a true story about an experience involving laughter." },
];

const byId = (id) => document.getElementById(id);
const topicFor = (id) => topics.find((topic) => topic.id === Number(id));
const essayInput = byId("essay-text");
const titleInput = byId("essay-title");
const promptChoice = byId("prompt-choice");
const storageKey = "folio.review-history.v1";
const scores = new Intl.NumberFormat("en", { maximumFractionDigits: 1 });
const dates = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });
const readingLink = "https://project-archive.inf.ed.ac.uk/msc/20236741/msc_proj.pdf#page=55";
const reportLayout = byId("report-layout");
const reportTabs = document.querySelector(".report-tabs");
const saveButton = byId("save-review");
const editButton = byId("edit-review");
const topicShelf = byId("topic-shelf");
const editor = document.querySelector(".editor");
const scorePanel = document.querySelector(".score-panel");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
let latestReport = null;
let latestOrigin = null;
let draftOrigin = null;
let visibleReport = null;
let screen = "home";
let samplePromise;
let bookLift;

function element(tag, className, value) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (value !== undefined) node.textContent = value;
  return node;
}

function announce(text) {
  byId("announcement").textContent = text;
}

function status(id, message = "", tone = "") {
  const node = byId(id);
  node.textContent = message;
  node.dataset.tone = tone;
  node.hidden = !message;
}

function wordLabel(text) {
  const count = (text.match(/[\p{L}\p{N}]+(?:['’-][\p{L}\p{N}]+)*/gu) || []).length;
  return count + (count === 1 ? " word" : " words");
}

function updateEditor() {
  const topic = topicFor(promptChoice.value);
  byId("word-count").textContent = wordLabel(essayInput.value);
  byId("prompt-kind").textContent = topic.kind;
  byId("prompt-title").textContent = topic.title;
  byId("prompt-summary").textContent = topic.summary;
  byId("prompt-range").textContent = "Prompt rubric range " + topic.min + "–" + topic.max;
  const reading = byId("desk-reading");
  reading.hidden = topic.kind !== "Source-based response";
  if (reading.dataset.topic !== String(topic.id)) {
    reading.open = false;
    reading.dataset.topic = String(topic.id);
    reading.dataset.state = "";
    byId("desk-reading-text").hidden = true;
    status("desk-reading-status");
  }
  byId("assigned-reading").href = readingLink;
  if (draftOrigin && Number(draftOrigin.topic) !== topic.id) draftOrigin = null;
}

function initTopics() {
  byId("history-topic").add(new Option("All topics", ""));
  for (const topic of topics) {
    promptChoice.add(new Option(topic.title, topic.id));
    byId("history-topic").add(new Option(topic.title, topic.id));
    const link = element("a", "topic-book");
    link.href = "#write/" + topic.id;
    link.dataset.topic = topic.id;
    link.setAttribute("aria-label", topic.title);
    const volume = element("span", "book-volume");
    const cover = element("span", "book-cover");
    cover.append(element("span", "book-ornament"), element("strong", "book-title", topic.title),
      element("span", "book-kind", topic.kind === "Source-based response" ? "Reading" : topic.kind));
    cover.setAttribute("aria-hidden", "true");
    const description = element("span", "sr-only", topic.kind + ". " + topic.summary);
    description.id = "shelf-topic-" + topic.id;
    link.setAttribute("aria-describedby", description.id);
    volume.append(cover);
    link.append(volume, description);
    link.addEventListener("pointerenter", () => previewTopic(topic));
    link.addEventListener("focus", () => previewTopic(topic));
    link.addEventListener("click", openTopic);
    topicShelf.append(link);
  }
  promptChoice.value = "3";
  updateEditor();
  previewTopic(topicFor(promptChoice.value));
}

function previewTopic(topic) {
  for (const book of topicShelf.children) book.toggleAttribute("data-preview", Number(book.dataset.topic) === topic.id);
  byId("catalog-kind").textContent = topic.kind;
  byId("catalog-title").textContent = topic.title;
  byId("catalog-summary").textContent = topic.summary;
  byId("catalog-range").textContent = "Rubric " + topic.min + "–" + topic.max;
}

async function openTopic(event) {
  if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey ||
      event.altKey || reducedMotion.matches) return;
  const link = event.currentTarget;
  const volume = link.querySelector(".book-volume");
  if (!volume.animate) return;
  event.preventDefault();
  bookLift?.cancel();
  link.setAttribute("data-opening", "");
  const origin = location.hash;
  const lift = volume.animate([
    { transform: getComputedStyle(volume).transform, opacity: 1 },
    { transform: "translateY(-35px) rotateX(15deg) rotateY(-20deg) scale(1.08)", opacity: .17 },
  ], { duration: 190, easing: "cubic-bezier(.22, .72, .29, 1)", fill: "forwards" });
  bookLift = lift;
  try {
    await lift.finished;
    if (location.hash === origin && bookLift === lift) {
      history.pushState(null, "", link.hash);
      route();
    }
  } catch { /* The user picked another book or navigated away. */ }
  finally {
    if (bookLift === lift) bookLift = null;
    lift.cancel();
    link.removeAttribute("data-opening");
  }
}

function animateArrival(panel, animation) {
  if (reducedMotion.matches) return;
  panel.classList.remove(animation);
  // Make repeated openings restart the CSS animation.
  void panel.offsetWidth;
  panel.classList.add(animation);
}

function show(name, nav = name, { focusTarget = byId("main"), scrollTop = true } = {}) {
  const previous = screen;
  for (const section of document.querySelectorAll("[data-screen]")) {
    section.hidden = section.dataset.screen !== name;
  }
  for (const link of document.querySelectorAll("[data-nav]")) {
    if (link.dataset.nav === nav) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  screen = name;
  document.title = ({ home: "Essay practice", write: "Writing desk", report: "Essay review", history: "Essay history",
    compare: "Compare drafts" })[name] + " - Folio";
  if (scrollTop) window.scrollTo(0, 0);
  focusTarget.focus({ preventScroll: true });
  if (previous !== name && name === "write") animateArrival(editor, "page-turn");
  if (previous !== name && name === "report") animateArrival(scorePanel, "score-arrival");
}

function go(hash) {
  if (location.hash === hash) route();
  else location.hash = hash;
}

function hasScore(review) {
  return Number.isFinite(review?.prediction?.score) && Number.isFinite(review?.rubric?.min) &&
    Number.isFinite(review?.rubric?.max);
}

function readHistory() {
  const value = JSON.parse(localStorage.getItem(storageKey) || "[]");
  if (!Array.isArray(value)) throw new Error("Saved reviews could not be read.");
  return value;
}

function entries() {
  return readHistory().filter((item) => item && typeof item.id === "string" && typeof item.essay === "string" &&
    typeof item.title === "string" && Number.isFinite(item.savedAt) && Math.abs(item.savedAt) <= 8.64e15 &&
    topicFor(item.topic) && hasScore(item.review));
}

async function updateHistory(transform) {
  const write = () => localStorage.setItem(storageKey, JSON.stringify(transform(readHistory())));
  // Serialize read-modify-write operations across browser tabs where supported.
  if (navigator.locks) await navigator.locks.request(storageKey, write);
  else write();
}

async function saveReport(report) {
  const id = crypto.randomUUID?.() || Date.now().toString(36) + Math.random().toString(36).slice(2);
  const saved = { ...report, id, savedAt: Date.now() };
  await updateHistory((items) => [saved, ...items]);
  return saved;
}

function savedHash(report) {
  return "#saved/" + encodeURIComponent(report.id);
}

function setPanel(panel) {
  reportLayout.dataset.panel = panel;
  for (const button of document.querySelectorAll("[data-panel][aria-pressed]")) {
    button.setAttribute("aria-pressed", String(button.dataset.panel === panel));
  }
}

function renderEssay(essay, note) {
  const reader = byId("report-essay");
  if (!note) {
    reader.textContent = essay;
    return;
  }
  const chars = Array.from(essay); // Python span offsets count code points.
  const passage = element("mark", "", chars.slice(note.start, note.end).join(""));
  passage.tabIndex = -1;
  reader.replaceChildren(chars.slice(0, note.start).join(""), passage, chars.slice(note.end).join(""));
  return passage;
}

function selectNote(button, note) {
  for (const node of reportLayout.querySelectorAll(".note-button, .source-match button")) {
    node.setAttribute("aria-pressed", String(node === button));
  }
  const passage = renderEssay(visibleReport.essay, note);
  setPanel("essay");
  passage.scrollIntoView({ block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth" });
  passage.focus({ preventScroll: true });
}

function renderPassageButtons(id, notes) {
  const container = byId(id);
  container.replaceChildren();
  for (const note of notes) {
    const button = element("button", "note-button");
    button.type = "button";
    button.setAttribute("aria-controls", "report-essay");
    button.setAttribute("aria-pressed", "false");
    button.append(element("strong", "", note.title), element("span", "", note.detail));
    button.addEventListener("click", () => selectNote(button, note));
    container.append(button);
  }
}

function renderFeedback(report) {
  const chars = Array.from(report.essay);
  const hasOffsets = (span) => span && Number.isInteger(span.start) && Number.isInteger(span.end) &&
    span.start >= 0 && span.end > span.start && span.end <= chars.length;
  const details = byId("passage-details");
  details.open = false;
  details.hidden = true;
  byId("passage-notes").replaceChildren();

  if (report.sample) {
    byId("feedback-title").textContent = "Sample revision notes";
    byId("feedback-caption").textContent = "Select a note to find its passage.";
    renderPassageButtons("feedback-notes", report.notes.filter(hasOffsets));
    return;
  }

  const spans = Array.isArray(report.review.spans) ? report.review.spans.filter(hasOffsets) : [];
  const preview = (span) => {
    const text = chars.slice(span.start, span.end).join("").trim().replace(/\s+/gu, " ");
    return "“" + (text.length > 90 ? text.slice(0, 90).trimEnd() + "…" : text) + "”";
  };
  const checks = [];
  const seen = new Set();
  const repeats = spans.filter((span) => span.exact_repeated_span).sort((a, b) => b.start - a.start);
  for (const span of repeats) {
    const wording = chars.slice(span.start, span.end).join("").toLowerCase().match(/[\p{L}\p{N}]+/gu)?.join(" ");
    if (!wording || seen.has(wording)) continue;
    seen.add(wording);
    checks.push({ ...span, title: "Check repeated wording", detail: preview(span) });
    if (checks.length === 3) break;
  }
  byId("feedback-title").textContent = "Writing checks";
  byId("feedback-caption").textContent = checks.length
    ? "This wording appears elsewhere in the essay. Select a passage to check whether the repetition is intentional."
    : "No repeated passages flagged in the analyzed text.";
  renderPassageButtons("feedback-notes", checks);

  const sensitivity = spans.filter((span) => Number.isFinite(span.delta_raw) &&
    (span.model_sensitivity === "positive" || span.model_sensitivity === "negative")).slice(0, 2).map((span) => {
    const change = scores.format(Math.abs(span.delta_raw));
    const direction = span.delta_raw > 0 ? "fell" : "rose";
    const units = change === "1" ? " point" : " points";
    return { ...span, title: "Estimate " + direction + " by " + change + units + " without this passage", detail: preview(span) };
  });
  renderPassageButtons("passage-notes", sensitivity);
  details.hidden = !sensitivity.length;
}

function renderReport(report) {
  visibleReport = report;
  reportLayout.hidden = false;
  reportTabs.hidden = false;
  editButton.disabled = false;
  const topic = topicFor(report.topic);
  const review = report.review;
  const { min, max } = review.rubric;
  byId("report-kind").textContent = report.sample ? "Sample report" : "Essay review";
  byId("report-title").textContent = report.title;
  byId("report-topic").textContent = topic.title + " · " + topic.kind;
  byId("report-score").textContent = scores.format(review.prediction.score);
  byId("report-scale").textContent = "/ " + max;
  byId("report-score-caption").textContent = "Prompt rubric range " + min + "–" + max + " · Practice estimate";
  byId("report-words").textContent = wordLabel(report.essay);
  const compareLink = byId("compare-review");
  compareLink.hidden = Boolean(report.sample);
  compareLink.href = compareHash(report.id || "latest");
  saveButton.hidden = Boolean(report.sample);
  saveButton.textContent = report.id ? "Saved to history" : "Save to history";
  saveButton.disabled = Boolean(report.id);
  editButton.textContent = report.sample ? "Use as a draft ↗" : "Revise draft ↗";
  status("report-status");
  const context = [];
  if (review.input_diagnostics?.truncated) context.push("The model reviewed part of this essay. Treat the estimate as partial.");
  if (topic.kind === "Source-based response" && !review.prediction.source_passage_conditioned) {
    context.push("This estimate uses your essay alone. Check factual details against the assigned reading.");
  }
  byId("report-context").textContent = context.join(" ");
  byId("report-context").hidden = !context.length;
  const traits = byId("report-traits");
  traits.replaceChildren();
  for (const [key, trait] of Object.entries(review.prediction.traits || {})) {
    if (!Number.isFinite(trait?.score) || !Number.isFinite(trait.min) || !Number.isFinite(trait.max) || trait.max <= trait.min) continue;
    const row = element("li", "trait");
    const label = key.replaceAll("_", " ").replace(/^./, (char) => char.toUpperCase());
    const track = element("span", "trait-track");
    const fill = element("span", "trait-fill");
    fill.style.width = Math.max(0, Math.min(100, (trait.score - trait.min) / (trait.max - trait.min) * 100)) + "%";
    track.setAttribute("aria-hidden", "true");
    track.append(fill);
    row.append(element("span", "", label), element("span", "muted", scores.format(trait.score) + " / " + trait.max), track);
    traits.append(row);
  }
  renderEssay(report.essay);
  renderFeedback(report);
  resetReportReading(topic);
  setPanel("feedback");
  show("report", report.sample ? "sample" : (report.id ? "history" : "write"));
}

function showHistory() {
  const container = byId("history-list");
  container.replaceChildren();
  status("history-status");
  try {
    const list = entries().sort((a, b) => b.savedAt - a.savedAt);
    const search = byId("history-search").value.trim().toLowerCase();
    const topic = byId("history-topic").value;
    const matching = list.filter((report) => (!topic || String(report.topic) === topic) &&
      (!search || [report.title, report.essay, topicFor(report.topic).title].some((field) => field.toLowerCase().includes(search))));
    if (!matching.length) {
      container.append(element("p", "history-empty", list.length ? "No saved reviews match these filters." : "Your saved reviews will appear here after you save an essay."));
    }
    for (const report of matching) {
      const card = element("article", "history-card");
      const description = element("div");
      const title = element("a", "history-entry", report.title);
      title.href = savedHash(report);
      description.append(title, element("p", "history-detail", topicFor(report.topic).title + " · " + dates.format(report.savedAt)));
      const actions = element("div", "history-actions");
      const remove = element("button", "remove-button", "Remove");
      remove.type = "button";
      remove.setAttribute("aria-label", "Remove " + report.title + " from history");
      remove.addEventListener("click", async () => {
        if (!window.confirm("Remove this essay review from this browser’s history?")) return;
        remove.disabled = true;
        try {
          await updateHistory((items) => items.filter((item) => item?.id !== report.id));
          if (latestReport?.id === report.id) latestReport = null;
          if (screen === "history") {
            showHistory();
            status("history-status", "Review removed.", "success");
            byId("history-search").focus();
          }
        } catch {
          status("history-status", "Couldn’t remove this review. Check this browser’s storage settings.", "error");
        } finally {
          remove.disabled = false;
        }
      });
      actions.append(element("span", "history-score", scores.format(report.review.prediction.score) + " / " + report.review.rubric.max), remove);
      card.append(description, actions);
      container.append(card);
    }
  } catch {
    status("history-status", "Saved reviews are unavailable. Check this browser’s storage settings.", "error");
  }
}

function compareHash(current = "", reference = "") {
  return "#compare" + [current, reference].filter(Boolean).map((key) => "/" + encodeURIComponent(key)).join("");
}

function comparisonLabel(report) {
  return report.title + (report.id ? " · " + dates.format(report.savedAt) : " · This session");
}

function scoreChange(before, after) {
  // Show the change between the estimates printed on the two drafts.
  const difference = Number(scores.format(after)) - Number(scores.format(before));
  const rounded = Math.round(difference * 10) / 10;
  return (rounded > 0 ? "+" : "") + scores.format(rounded || 0);
}

function comparableDrafts(reference, current) {
  return Number(reference.topic) === Number(current.topic) &&
    reference.review.rubric.min === current.review.rubric.min && reference.review.rubric.max === current.review.rubric.max;
}

function renderComparedText(id, text, parts, tag) {
  const container = byId(id);
  container.replaceChildren();
  if (!parts) container.textContent = text;
  else for (const part of parts) container.append(part.changed ? element(tag, "", part.text) : part.text);
}

function renderComparison(reference, current) {
  const scale = current.review.rubric.max;
  const before = reference.review.prediction;
  const after = current.review.prediction;
  byId("compare-delta").textContent = scoreChange(before.score, after.score) + " on the " +
    current.review.rubric.min + "–" + scale + " scale";
  for (const [name, report] of [["reference", reference], ["current", current]]) {
    byId(name + "-title").textContent = report.title;
    byId(name + "-score").textContent = scores.format(report.review.prediction.score) + " / " + scale +
      " · " + wordLabel(report.essay);
  }
  const rows = byId("comparison-trait-rows");
  rows.replaceChildren();
  for (const [key, trait] of Object.entries(after.traits || {})) {
    const earlier = before.traits?.[key];
    if (!Number.isFinite(trait?.score) || !Number.isFinite(earlier?.score) ||
        trait.min !== earlier.min || trait.max !== earlier.max) continue;
    const row = element("tr");
    const name = element("th", "", key.replaceAll("_", " ").replace(/^./, (char) => char.toUpperCase()));
    name.scope = "row";
    row.append(name, element("td", "", scores.format(earlier.score) + " / " + trait.max),
      element("td", "", scores.format(trait.score) + " / " + trait.max),
      element("td", "", scoreChange(earlier.score, trait.score)));
    rows.append(row);
  }
  byId("comparison-traits").hidden = !rows.children.length;
  const diff = compareText(reference.essay, current.essay);
  renderComparedText("reference-text", reference.essay, diff?.left, "del");
  renderComparedText("current-text", current.essay, diff?.right, "ins");
  byId("comparison-legend").hidden = !diff || reference.essay === current.essay;
  byId("comparison").hidden = false;
}

function showComparison(currentKey, referenceKey) {
  const currentChoice = byId("compare-current");
  const referenceChoice = byId("compare-reference");
  let saved = [];
  status("compare-status");
  byId("comparison").hidden = true;
  byId("compare-topic").hidden = true;
  byId("comparison-traits").open = false;
  try {
    saved = entries().sort((a, b) => b.savedAt - a.savedAt);
  } catch {
    status("compare-status", "Saved reviews are unavailable in this browser.", "error");
  }
  const reports = new Map(saved.map((report) => [report.id, report]));
  if (latestReport && !latestReport.id) reports.set("latest", latestReport);
  if (!currentKey) {
    const draftWithReference = saved.find((draft, index) => saved.slice(index + 1).some((other) => comparableDrafts(draft, other)));
    currentKey = (draftWithReference || saved[0])?.id || (latestReport && !latestReport.id ? "latest" : "");
  }
  const current = reports.get(currentKey);
  currentChoice.replaceChildren();
  referenceChoice.replaceChildren();
  if (!current) currentChoice.add(new Option("Choose a reviewed draft", ""));
  for (const [id, report] of reports) currentChoice.add(new Option(comparisonLabel(report), id));
  currentChoice.value = current ? currentKey : "";
  currentChoice.disabled = !reports.size;
  const references = new Map();
  if (current) {
    for (const [id, report] of reports) {
      if (id !== currentKey && comparableDrafts(report, current)) references.set(id, report);
    }
    if ((current === latestReport || (current.id && current.id === latestReport?.id)) && latestOrigin && !latestOrigin.id) {
      references.set("revision-source", latestOrigin);
    }
    byId("compare-topic").textContent = topicFor(current.topic).title;
    byId("compare-topic").hidden = false;
  }

  if (!references.has(referenceKey)) {
    const preferred = current?.previousId || "revision-source";
    referenceKey = references.has(preferred) ? preferred : references.keys().next().value;
  }
  if (!references.size) referenceChoice.add(new Option("No other draft for this prompt", ""));
  for (const [id, report] of references) referenceChoice.add(new Option(comparisonLabel(report), id));
  referenceChoice.value = referenceKey || "";
  referenceChoice.disabled = !references.size;
  if (current && referenceKey) renderComparison(references.get(referenceKey), current);
  else if (byId("compare-status").hidden) {
    status("compare-status", current
      ? "Review a revision or save another review for this prompt to compare the drafts."
      : "Review an essay or choose a saved draft to start a comparison.");
  }
}

async function request(path, options) {
  const response = await fetch(path, options);
  const json = await response.json();
  if (!response.ok) {
    const error = new Error(response.status === 400 && json.error ? json.error : "The review couldn’t finish.");
    error.status = response.status;
    throw error;
  }
  return json;
}

async function loadDeskReading() {
  const panel = byId("desk-reading");
  if (!panel.open || panel.hidden || panel.dataset.state) return;
  const topic = panel.dataset.topic;
  panel.dataset.state = "loading";
  status("desk-reading-status", "Opening the assigned reading.");
  try {
    const reading = await request("/api/reading?essay_set=" + encodeURIComponent(topic));
    if (panel.dataset.topic !== topic) return;
    byId("assigned-reading").href = reading.source_url;
    byId("desk-reading-text").textContent = reading.text || "";
    byId("desk-reading-text").hidden = !reading.text;
    status("desk-reading-status", reading.text ? "" : "The local reading is unavailable. You can open the original below.");
    panel.dataset.state = "loaded";
  } catch {
    if (panel.dataset.topic !== topic) return;
    status("desk-reading-status", "Couldn’t open the local reading. Reopen this panel to retry.", "error");
    panel.dataset.state = "";
  }
}

function resetReportReading(topic) {
  byId("report-reading-panel").hidden = topic.kind !== "Source-based response";
  const panel = byId("report-reading");
  panel.open = false;
  panel.dataset.state = "";
  status("report-reading-status");
  byId("source-matches").replaceChildren();
  byId("full-reading").open = false;
  byId("full-reading").hidden = true;
  byId("report-reading-text").textContent = "";
  byId("report-reading-link").href = readingLink;
}

async function loadReportReading() {
  const report = visibleReport;
  const panel = byId("report-reading");
  if (!report || !panel.open || byId("report-reading-panel").hidden || panel.dataset.state) return;
  panel.dataset.state = "loading";
  status("report-reading-status", "Finding passages to check.");
  try {
    const reading = await request("/api/reading", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ essay_set: Number(report.topic), essay: report.essay }),
    });
    if (visibleReport !== report) return;
    byId("report-reading-link").href = reading.source_url;
    byId("report-reading-text").textContent = reading.text || "";
    byId("full-reading").hidden = !reading.text;
    const message = !reading.text ? "The local reading is unavailable. You can open the original below." :
      reading.matches.length ? "The excerpts share wording with your essay. Check each one against the reading and the prompt." :
      "No excerpts shared enough wording with the analyzed sentences. You can read the full passage below.";
    status("report-reading-status", message);
    if (reading.matches.length) {
      const essayChars = Array.from(report.essay);
      const sourceChars = Array.from(reading.text);
      for (const match of reading.matches) {
        const [start, end] = match.essay_span;
        const [sourceStart, sourceEnd] = match.source_span;
        const card = element("article", "source-match");
        const preview = essayChars.slice(start, Math.min(end, start + 110)).join("") + (end > start + 110 ? "…" : "");
        const button = element("button", "text-link", "“" + preview + "”");
        button.type = "button";
        button.setAttribute("aria-controls", "report-essay");
        button.setAttribute("aria-pressed", "false");
        button.addEventListener("click", () => selectNote(button, { start, end }));
        card.append(button, element("blockquote", "", sourceChars.slice(sourceStart, sourceEnd).join("")));
        byId("source-matches").append(card);
      }
    }
    panel.dataset.state = "loaded";
  } catch {
    if (visibleReport !== report) return;
    status("report-reading-status", "Couldn’t check the local reading. Reopen this panel to retry.", "error");
    panel.dataset.state = "";
  }
}

async function openSample() {
  visibleReport = null;
  byId("report-title").textContent = "Opening the sample report";
  byId("report-kind").textContent = "Sample report";
  byId("report-topic").textContent = "";
  reportLayout.hidden = true;
  status("report-status");
  reportTabs.hidden = true;
  saveButton.hidden = true;
  byId("compare-review").hidden = true;
  editButton.disabled = true;
  editButton.textContent = "Use as a draft ↗";
  show("report", "sample");
  try {
    samplePromise ||= request("/folio-sample.json").catch((error) => {
      samplePromise = null;
      throw error;
    });
    const sample = await samplePromise;
    if (location.hash !== "#sample") return;
    renderReport({ ...sample, sample: true });
  } catch {
    if (location.hash === "#sample") {
      byId("report-title").textContent = "Sample report unavailable";
      status("report-status", "Select Sample report to try again.", "error");
    }
  }
}

function route() {
  bookLift?.cancel();
  const [page, value, reference] = location.hash.slice(1).split("/");
  if (page === "write") {
    const topic = topicFor(value);
    if (topic) promptChoice.value = String(topic.id);
    updateEditor();
    show("write");
  } else if (page === "review" && latestReport) {
    if (latestReport.id) history.replaceState(null, "", savedHash(latestReport));
    renderReport(latestReport);
  } else if (page === "review") {
    go("#write");
  } else if (page === "sample") {
    openSample();
  } else if (page === "saved" && value) {
    let saved;
    try { saved = entries().find((item) => item.id === decodeURIComponent(value)); } catch { /* Show an unavailable state. */ }
    if (saved) {
      renderReport(saved);
    } else {
      history.replaceState(null, "", "#history");
      show("history");
      showHistory();
      status("history-status", "This saved review is unavailable in this browser.", "error");
    }
  } else if (page === "shelf") {
    const fromHome = screen === "home" && !byId("shelf").closest("[hidden]");
    show("home", "home", { focusTarget: byId("shelf-title"), scrollTop: false });
    byId("shelf").scrollIntoView({ block: "start", behavior: fromHome && !reducedMotion.matches ? "smooth" : "instant" });
    const hovered = topicShelf.querySelector(".topic-book:hover");
    previewTopic(topicFor(hovered?.dataset.topic || promptChoice.value));
  } else if (page === "history") {
    show("history");
    showHistory();
  } else if (page === "compare") {
    let currentKey, referenceKey;
    try {
      currentKey = decodeURIComponent(value || "");
      referenceKey = decodeURIComponent(reference || "");
    } catch { /* Start with the default selection if a link is malformed. */ }
    showComparison(currentKey, referenceKey);
    show("compare", "history");
  } else {
    show("home");
  }
}

byId("review-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const submit = byId("submit-review");
  if (submit.disabled) return;
  const topic = topicFor(promptChoice.value);
  const essay = essayInput.value.trim();
  if (!essay) {
    status("editor-status", "Enter your essay before requesting a review.", "error");
    essayInput.focus();
    return;
  }
  const enteredTitle = titleInput.value.trim();
  const title = enteredTitle || topic.title;
  const origin = Number(draftOrigin?.topic) === topic.id ? draftOrigin : null;
  const saveChoice = byId("save-automatically");
  const save = saveChoice.checked;
  submit.disabled = true;
  submit.textContent = "Reviewing…";
  status("editor-status", "Reading your draft and preparing feedback.");
  try {
    const review = await request("/api/review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ essay_set: topic.id, essay })
    });
    if (!hasScore(review)) throw new Error("Incomplete review");
    latestReport = { title, topic: topic.id, essay, review };
    latestOrigin = origin?.sample ? null : origin;
    if (latestOrigin?.id) latestReport.previousId = latestOrigin.id;
    let saveFailed = false;
    if (save) {
      try {
        latestReport = await saveReport(latestReport);
        if (screen === "history") showHistory();
      } catch {
        saveFailed = true;
      }
    }
    status("editor-status");
    const reportUrl = latestReport.id ? savedHash(latestReport) : "#review";
    const draftMatches = essayInput.value.trim() === essay && titleInput.value.trim() === enteredTitle &&
      Number(promptChoice.value) === topic.id;
    if (draftMatches && !saveFailed) saveChoice.checked = false;
    if (screen === "write" && draftMatches) {
      history.pushState(null, "", reportUrl);
      renderReport(latestReport);
      if (saveFailed) status("report-status", "Couldn’t save this review. Check your browser’s storage and try again.", "error");
      else if (latestReport.id) status("report-status", "Review saved in this browser.", "success");
    } else {
      status("editor-status", saveFailed ? "Review ready. Saving failed." : "Review ready.", saveFailed ? "error" : "success");
      const link = element("a", "text-link", " Open report");
      link.href = reportUrl;
      byId("editor-status").append(link);
      announce("Essay review ready.");
    }
  } catch (error) {
    const message = error.status === 400 ? error.message + " Your draft is still here." :
      "The review couldn’t finish. Your draft is still here. Try again.";
    status("editor-status", message, "error");
  } finally {
    submit.disabled = false;
    submit.textContent = "Review essay ↗";
  }
});

editButton.addEventListener("click", () => {
  const report = visibleReport;
  if (!report) return;
  const currentEssay = essayInput.value.trim();
  if (currentEssay && currentEssay !== report.essay &&
      !window.confirm("Replace the draft on your writing desk with this essay?")) return;
  titleInput.value = report.title;
  essayInput.value = report.essay;
  promptChoice.value = String(report.topic);
  draftOrigin = report.sample ? null : report;
  byId("save-automatically").checked = false;
  status("editor-status");
  go("#write");
});

byId("new-draft").addEventListener("click", () => {
  if ((titleInput.value || essayInput.value) &&
      !window.confirm("Start a blank draft? The title and text on the writing desk will be cleared.")) return;
  titleInput.value = "";
  essayInput.value = "";
  draftOrigin = null;
  byId("save-automatically").checked = false;
  status("editor-status");
  updateEditor();
  animateArrival(editor, "page-turn");
  titleInput.focus();
});

saveButton.addEventListener("click", async () => {
  const report = visibleReport;
  if (!report || report.sample || report.id || saveButton.disabled) return;
  saveButton.disabled = true;
  try {
    const saved = await saveReport(report);
    if (latestReport === report) latestReport = saved;
    if (screen === "report" && visibleReport === report) {
      history.replaceState(null, "", savedHash(saved));
      renderReport(saved);
      status("report-status", "Review saved in this browser.", "success");
    } else if (screen === "history") {
      showHistory();
    }
  } catch {
    if (screen === "report" && visibleReport === report) {
      status("report-status", "Couldn’t save this review. Check your browser’s storage and try again.", "error");
      saveButton.disabled = false;
    }
  }
});
essayInput.addEventListener("input", updateEditor);
promptChoice.addEventListener("change", updateEditor);
byId("desk-reading").addEventListener("toggle", loadDeskReading);
byId("report-reading").addEventListener("toggle", loadReportReading);
byId("history-search").addEventListener("input", showHistory);
byId("history-topic").addEventListener("change", showHistory);
byId("compare-current").addEventListener("change", (event) => go(compareHash(event.target.value)));
byId("compare-reference").addEventListener("change", (event) => {
  const current = byId("compare-current").value;
  history.replaceState(null, "", compareHash(current, event.target.value));
  showComparison(current, event.target.value);
  byId("compare-reference").focus();
});
for (const button of document.querySelectorAll(".report-tabs button")) {
  button.addEventListener("click", () => setPanel(button.dataset.panel));
}
document.querySelector(".skip-link").addEventListener("click", (event) => {
  event.preventDefault();
  byId("main").focus();
});
document.querySelector('[data-nav="sample"]').addEventListener("click", () => {
  if (location.hash === "#sample" && !visibleReport) openSample();
});
window.addEventListener("hashchange", route);
window.addEventListener("storage", (event) => {
  if ((event.key === storageKey || event.key === null) && screen === "history") showHistory();
  if ((event.key === storageKey || event.key === null) && screen === "compare") {
    showComparison(byId("compare-current").value, byId("compare-reference").value);
  }
});
initTopics();
route();


const $ = (id) => document.getElementById(id);

const LINES = {
  normal: ["The bus leaves at nine and we need our shoes.", "My favourite sandwich has cheese and pickles."],
  happy: ["We're having pancakes for dinner! Best day ever!", "The puppy followed me all the way home!"],
  sad: ["My ice cream fell on the ground.", "Everyone went to the party without me."],
  angry: ["Who ate my last cookie? Clean your bedroom!", "Stop drawing moustaches on the cat!"],
  sarcastic: ["Oh great, more homework. Just what I wanted.", "Wow, what a beautiful pile of dirty socks."],
  excited: ["Quick, come and see, it's snowing outside!", "We won! We actually won the whole thing!"],
  scared: ["Did you hear that? Something is under the stairs.", "Please don't turn off the light yet."],
  whispering: ["Shh, the dragon is asleep. Walk very quietly.", "I hid the chocolate behind the books."],
};

let state = { speakers: [], moods: [], job: { status: "idle", messages: [] }, problems: {} };
let clip = null;
let recorder = null;
let playing = null;
let seenJob = "";

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

let noticeTimer;
function notice(message, bad = false) {
  clearTimeout(noticeTimer);
  $("notice").textContent = message;
  $("notice").className = bad ? "bad" : "";
  $("notice").hidden = !message;
  if (message && !bad) noticeTimer = setTimeout(() => notice(""), 5000);
}

async function api(path, options = {}) {
  if (options.json) {
    options = { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(options.json) };
  }
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("The app is not running. Start it again, then reload this page.");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || "That didn't work. Check what you entered and try again.");
  return body;
}

/** 75 becomes "1 min 15 s". */
function clock(seconds = 0) {
  return seconds < 60 ? `${seconds} s` : `${Math.floor(seconds / 60)} min ${seconds % 60} s`;
}

/** Run an action with its button disabled, showing any error. */
async function attempt(button, action) {
  if (button) button.disabled = true;
  try {
    await action();
  } catch (error) {
    notice(error.message, true);
  } finally {
    if (button) button.disabled = false;
    if (button === $("save")) button.disabled = !clip;
  }
}

// Tabs

const tabs = [...document.querySelectorAll("[role=tab]")];
function show(tab) {
  for (const other of tabs) {
    const active = other === tab;
    other.setAttribute("aria-selected", active);
    other.tabIndex = active ? 0 : -1;
    $(other.getAttribute("aria-controls")).hidden = !active;
  }
}
tabs.forEach((tab, i) => {
  tab.onclick = () => show(tab);
  tab.onkeydown = (event) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    const next = tabs[(i + step + tabs.length) % tabs.length];
    show(next);
    next.focus();
  };
});

// Drawing the current state

function moodChips(box, name, moods) {
  const wanted = box.querySelector(":checked")?.value;
  const known = [...box.querySelectorAll("input")].map((i) => i.value);
  if (known.join("\n") === moods.join("\n")) return;
  box.replaceChildren(...moods.map((mood, i) => el("label", {},
    el("input", { type: "radio", name, value: mood, checked: mood === wanted || (i === 0 && !moods.includes(wanted)) }),
    el("span", { textContent: mood }))));
}

function options(select, items) {
  const wanted = select.value;
  select.replaceChildren(...items.map(([value, text]) => el("option", { value, textContent: text })));
  if (items.some(([value]) => String(value) === wanted)) select.value = wanted;
}

const seconds = (n) => (n >= 90 ? `${(n / 60).toFixed(1)} minutes` : `${n.toFixed(0)} ${n.toFixed(0) === "1" ? "second" : "seconds"}`);
const clips = (n) => `${n} ${n === 1 ? "clip" : "clips"}`;

const opened = new Set(); // IDs of speakers whose clips are showing.
const expanded = new Set(); // IDs of speakers showing more than the first 50.
function drawLibrary() {
  $("library").replaceChildren(...state.speakers.map(speakerCard));
  const all = state.speakers.flatMap((s) => s.recordings);
  const linked = all.filter((r) => r.linked).length;
  $("link-summary").textContent = `Copied into the app: ${clips(all.length - linked)}. Linked: ${clips(linked)}.`;
}

function speakerCard(s) {
  const used = Object.entries(s.moods).filter(([, m]) => m.count).map(([mood, m]) => `${mood} ${m.count}`);
  const missing = Object.entries(s.moods).filter(([, m]) => !m.count).map(([mood]) => mood);
  const card = el("article", {},
    el("header", {}, el("h2", { textContent: s.name }), el("div", { className: "row" },
      el("button", { className: "quiet", textContent: "Rename", onclick: () => rename(s) }),
      el("button", { className: "quiet", textContent: "Export", onclick: (e) => attempt(e.target, async () => {
        const done = await api("/api/speakers/export", { json: { speaker: s.name } });
        notice(`Exported ${clips(done.count)} to ${done.path}`);
      }) }),
      el("button", { className: "quiet", textContent: "Delete", onclick: () => remove(s) }))),
    el("p", { className: "counts", textContent:
      `${clips(s.count)}, ${seconds(s.duration)}. ${used.length ? `Has: ${used.join(", ")}. ` : ""}${missing.length ? `Still to try: ${missing.join(", ")}.` : ""}` }));
  if (!s.consent) {
    card.append(el("p", { className: "row counts" }, "Reminder: permission isn't noted for this speaker yet.",
      el("button", { className: "quiet", textContent: "They agree", onclick: (e) => attempt(e.target, async () => {
        await api("/api/speakers/consent", { json: { speaker: s.name } });
        await refresh();
      }) })));
  }
  // Thousands of rows would make the page crawl, so long lists open on request.
  const shown = expanded.has(s.id) ? s.recordings : s.recordings.slice(0, 50);
  const list = el("details", { open: opened.has(s.id), ontoggle: () => (list.open ? opened.add(s.id) : opened.delete(s.id)) },
    el("summary", { textContent: "Recordings", ariaLabel: `Recordings of ${s.name}` }),
    el("ul", { className: "clips" }, ...shown.map((r, i) => el("li", {},
    el("p", {}, `${i + 1}. `, el("b", { textContent: r.mood }), ` ${r.text}`),
    el("button", { className: "quiet", textContent: "Play", ariaLabel: `Play ${r.text}`, onclick: () => {
      playing?.pause();
      playing = new Audio(`/api/recordings/${r.id}/audio`);
      playing.play().catch(() => notice("That clip could not be played.", true));
    } }),
    el("button", { className: "quiet", textContent: "Delete", ariaLabel: `Delete ${r.text}`, onclick: (e) => {
      if (confirm(`Delete "${r.text}"?`)) attempt(e.target, async () => {
        await api(`/api/recordings/${r.id}`, { method: "DELETE" });
        await refresh();
      });
    } })))));
  if (shown.length < s.recordings.length) {
    list.append(el("button", { className: "quiet", textContent: `Show all ${clips(s.count)}`, onclick: () => {
      expanded.add(s.id);
      drawLibrary();
    } }));
  }
  card.append(list);
  return card;
}

function rename(s) {
  const to = prompt("New name", s.name);
  if (to) attempt(null, async () => {
    await api("/api/speakers/rename", { json: { speaker: s.name, to } });
    if ($("speaker").value === s.name) $("speaker").value = to;
    await refresh();
  });
}

function remove(s) {
  if (confirm(`Delete ${s.name} with all their recordings, voices and speech? This can't be undone.`)) attempt(null, async () => {
    await api("/api/speakers/delete", { json: { speaker: s.name } });
    await refresh();
  });
}

const engineTitle = (name) => state.engines.find((e) => e.name === name)?.title ?? name;

/** Buttons for the tags in tags.py. Moods and pace wrap the selected words; pauses and sounds go in at the cursor. */
function drawTags(model) {
  const pace = state.engines.find((e) => e.name === model.engine)?.supports_speed ? ["slow", "fast"] : [];
  const button = (name, wraps) => el("button", { type: "button", className: "quiet", textContent: `<${name}>`, onclick: () => addTag(name, wraps) });
  $("tags").replaceChildren(
    ...[...model.mood_tags.filter(Boolean), ...pace, "long"].map((name) => button(name, true)),
    ...["pause", ...state.sounds].map((name) => button(name, false)));
}

function addTag(name, wraps) {
  const box = $("speech");
  const { selectionStart: start, selectionEnd: end } = box;
  const words = wraps ? box.value.slice(start, end) : "";
  const text = wraps ? `<${name}>${words}</${name}>` : `<${name}>`;
  box.setRangeText(text, wraps ? start : end, end, "end");
  if (wraps && !words) box.selectionStart = box.selectionEnd = start + name.length + 2; // Type between the tags.
  box.focus();
}

function drawSpeak() {
  const voices = state.speakers.filter((s) => s.models.length);
  $("no-voices").hidden = voices.length > 0;
  $("speak-form").hidden = !voices.length;
  options($("speak-speaker"), voices.map((s) => [s.name, s.name]));
  const voice = voices.find((s) => s.name === $("speak-speaker").value);
  if (!voice) return;
  const versions = [...voice.models].reverse();
  options($("speak-version"), versions.map((m, i) =>
    [m.version, `${m.version}${i ? "" : " (newest)"}: ${engineTitle(m.engine)}, ${new Date(m.created_at).toLocaleString()}`]));
  const model = versions.find((m) => String(m.version) === $("speak-version").value) ?? versions[0];
  moodChips($("speak-moods"), "speak-mood", model.moods);
  drawTags(model);
}

$("delete-version").onclick = (e) => {
  const speaker = $("speak-speaker").value;
  const version = Number($("speak-version").value);
  const label = $("speak-version").selectedOptions[0].textContent;
  if (confirm(`Delete this version of ${speaker}'s voice? This can't be undone.\n\n${label}\n\nRecordings and other versions are kept.`)) attempt(e.target, async () => {
    await api("/api/models/delete", { json: { speaker, version } });
    await refresh();
    notice(`Version ${version} of ${speaker}'s voice was deleted.`);
  });
};

const picked = new Set(); // IDs of ticked recordings.
let pickerShows = "";

function drawEngines() {
  const select = $("engine");
  const names = state.engines.map((e) => e.name).join();
  if (select.dataset.names === names) return;
  select.dataset.names = names;
  const group = (label, engines) => el("optgroup", { label }, ...engines.map((e) => el("option", { value: e.name, textContent: e.title })));
  select.replaceChildren(
    group("Original", state.engines.filter((e) => !e.experimental)),
    ...(state.engines.some((e) => e.experimental) ? [group("Experimental", state.engines.filter((e) => e.experimental))] : []));
}

const trainSpeaker = () => state.speakers.find((x) => x.name === $("train-speaker").value);

/** The recordings the form asks for, in library order. */
function chosenRecordings(s) {
  const which = document.querySelector("[name=which]:checked").value;
  if (which === "range") {
    const [from, to] = [Number($("range-from").value) || 1, Number($("range-to").value) || s.count];
    return s.recordings.slice(Math.max(from, 1) - 1, Math.max(to, 0));
  }
  return which === "pick" ? s.recordings.filter((r) => picked.has(r.id)) : s.recordings;
}

function drawPicker(s) {
  options($("pick-mood"), [["", "all moods"], ...[...new Set(s.recordings.map((r) => r.mood))].sort().map((m) => [m, m])]);
  const mood = $("pick-mood").value;
  // Rebuilt only when it would differ: training redraws the page every second.
  const shows = JSON.stringify([s.id, mood, s.recordings.map((r) => r.id)]);
  if (shows === pickerShows) return;
  pickerShows = shows;
  $("picker").replaceChildren(...s.recordings.map((r, i) => [r, i + 1]).filter(([r]) => !mood || r.mood === mood).map(([r, number]) =>
    el("label", {}, el("input", { type: "checkbox", value: r.id, checked: picked.has(r.id) }),
      el("span", {}, `${number}. `, el("b", { textContent: r.mood }), ` ${r.text}`))));
}

function tick(boxes, on) {
  for (const box of boxes) {
    box.checked = on;
    if (on) picked.add(box.value);
    else picked.delete(box.value);
  }
  drawTrain();
}

function drawTrain() {
  options($("train-speaker"), state.speakers.map((s) => [s.name, s.name]));
  const s = trainSpeaker();
  const which = document.querySelector("[name=which]:checked").value;
  const used = s ? chosenRecordings(s) : [];
  $("range-row").hidden = which !== "range";
  $("pick-row").hidden = which !== "pick";
  $("range-to").placeholder = s?.count ?? "";
  if (s && which === "pick") drawPicker(s);
  let summary = "Record some clips first.";
  if (s) {
    const moods = [...new Set(used.map((r) => r.mood))].sort();
    const duration = used.reduce((total, r) => total + r.duration, 0);
    summary = `${used.length < s.count ? `${used.length} of ` : ""}${clips(s.count)}, ${seconds(duration)}${moods.length ? `: ${moods.join(", ")}` : ""}.`;
    if (!used.length) summary = "No recordings chosen yet.";
    else if (duration < 180) summary += " It can train now, but three minutes or more, with several clips per mood, will sound much better.";
  }
  $("train-summary").textContent = summary;
  drawEngines();
  const engine = state.engines.find((e) => e.name === $("engine").value);
  $("engine-about").textContent = engine?.description ?? "";
  $("engine-problem").textContent = (engine?.experimental && engine.problem) || "";
  const cloud = !engine || engine.devices.includes("runpod");
  $("where").hidden = !cloud;
  if (!cloud) document.querySelector("[name=device][value=local]").checked = true;
  for (const device of ["local", "runpod"]) {
    $(`problem-${device}`).textContent = state.problems[device] ?? "";
  }
  const device = document.querySelector("[name=device]:checked").value;
  $("budget-row").hidden = device !== "runpod";
  $("cloud-switch").hidden = device !== "runpod" || !state.cloud.can_start;
  $("cloud-status").textContent = state.cloud.running ? "Cloud training is on." : "Cloud training is off.";
  $("cloud-start").hidden = state.cloud.running;
  $("cloud-stop").hidden = !state.cloud.running;
  $("budget").max = state.max_budget ?? "";
  if (!$("budget").value) $("budget").value = Math.min(state.default_budget, state.max_budget ?? Infinity);
  const job = state.job;
  const running = job.status === "running";
  $("start-training").disabled = running || !used.length || Boolean(state.problems[device] || $("engine-problem").textContent);
  $("job").hidden = job.status === "idle";
  $("job-title").textContent = {
    running: `Training ${job.speaker}... ${clock(job.seconds)}`,
    done: `${job.speaker}'s voice is ready (version ${job.version}).`,
    failed: `Training ${job.speaker} didn't work.`,
    cancelled: "Training stopped.",
  }[job.status] ?? "";
  const step = job.messages.map((m) => /Step (\d+) of (\d+)/.exec(m)).filter(Boolean).pop();
  $("job-bar").hidden = !running;
  if (step) $("job-bar").value = (100 * step[1]) / step[2];
  else $("job-bar").removeAttribute("value");
  const ending = job.status === "done" ? `${job.stopped ? `${job.stopped}\nThe voice was saved. ` : ""}Finished in ${clock(job.seconds)}. Open Speak to try it.` : job.error;
  const log = [...job.messages, ...(ending ? [ending] : [])].join("\n");
  if ($("job-log").textContent !== log) {
    $("job-log").textContent = log;
    $("job-log").scrollTop = $("job-log").scrollHeight;
  }
  $("job-stop").hidden = !running;
  $("finish-training").disabled = Boolean(job.stopping);
  $("finish-training").textContent = job.stopping ? "Stopping and saving..." : "Stop and keep the voice so far";
}

async function refresh() {
  state = await api("/api/state");
  $("names").replaceChildren(...state.speakers.map((s) => el("option", { value: s.name })));
  moodChips($("record-moods"), "mood", state.moods);
  drawLibrary();
  drawTrain();
  drawSpeak();
}

async function watchJob() {
  try {
    const running = state.job.status === "running";
    if (running) {
      state = await api("/api/state");
      drawTrain();
      if (state.job.status !== "running") await refresh();
      if (state.job.status === "done") notice(`${state.job.speaker}'s voice is ready. Open Speak to try it.`);
      if (state.job.status === "failed") notice(state.job.error, true);
    }
  } catch (error) {
    notice(error.message, true);
  }
  setTimeout(watchJob, 1000);
}

// Recording

/** Decode any audio the browser understands and re-encode it as 16-bit mono WAV. */
async function toWav(blob) {
  const context = new AudioContext();
  try {
    const audio = await context.decodeAudioData(await blob.arrayBuffer());
    const channels = Array.from({ length: audio.numberOfChannels }, (_, i) => audio.getChannelData(i));
    const view = new DataView(new ArrayBuffer(44 + audio.length * 2));
    const text = (at, value) => [...value].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
    text(0, "RIFF"); view.setUint32(4, 36 + audio.length * 2, true); text(8, "WAVEfmt ");
    view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
    view.setUint32(24, audio.sampleRate, true); view.setUint32(28, audio.sampleRate * 2, true);
    view.setUint16(32, 2, true); view.setUint16(34, 16, true); text(36, "data"); view.setUint32(40, audio.length * 2, true);
    for (let i = 0; i < audio.length; i++) {
      let sample = 0;
      for (const channel of channels) sample += channel[i] / channels.length;
      view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, sample)) * 32767, true);
    }
    return new File([view], "recording.wav", { type: "audio/wav" });
  } finally {
    context.close();
  }
}

function setClip(file) {
  if ($("preview").src) URL.revokeObjectURL($("preview").src);
  clip = file;
  $("preview").hidden = !file;
  if (file) $("preview").src = URL.createObjectURL(file);
  else $("preview").removeAttribute("src");
  $("save").disabled = !file;
}

async function startRecording() {
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (error) {
    throw new Error(error.name === "NotFoundError"
      ? "No microphone was found. Plug one in, or choose an audio file instead."
      : "The microphone is blocked. Allow it using the icon beside the web address, then try again, or choose an audio file.");
  }
  setClip(null);
  $("file").value = "";
  const chunks = [];
  const started = Date.now();
  recorder = new MediaRecorder(stream);
  const timer = setInterval(() => {
    const s = Math.floor((Date.now() - started) / 1000);
    $("clock").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}${s >= 15 ? " (keep it under 20 seconds)" : ""}`;
  }, 200);
  recorder.ondataavailable = (event) => chunks.push(event.data);
  recorder.onstop = () => {
    clearInterval(timer);
    stream.getTracks().forEach((track) => track.stop());
    const type = recorder.mimeType;
    recorder = null;
    $("mic").textContent = "Record again";
    $("mic").classList.remove("on");
    attempt($("mic"), async () => {
      try {
        setClip(await toWav(new Blob(chunks, { type })));
      } catch {
        throw new Error("That recording was too short. Try again.");
      }
    });
  };
  recorder.start();
  $("clock").textContent = "0:00";
  $("mic").textContent = "Stop";
  $("mic").classList.add("on");
}

$("mic").onclick = () => (recorder ? recorder.stop() : attempt($("mic"), startRecording));

$("file").onchange = () => attempt(null, async () => {
  const file = $("file").files[0];
  if (!file) return setClip(null);
  // WAV goes in unchanged; anything else is converted here, or by ffmpeg if the browser can't.
  setClip(/\.wav$/i.test(file.name) ? file : await toWav(file).catch(() => file));
});

const chosenMood = () => $("custom-mood").value.trim() || document.querySelector("[name=mood]:checked")?.value || "";

$("record-moods").onchange = () => { $("custom-mood").value = ""; };

$("idea").onclick = () => {
  const lines = LINES[chosenMood()] ?? Object.values(LINES).flat();
  const fresh = lines.filter((line) => line !== $("dialogue").value);
  $("dialogue").value = fresh[Math.floor(Math.random() * fresh.length)];
};

$("record-form").onsubmit = (event) => {
  event.preventDefault();
  attempt($("save"), async () => {
    const body = new FormData();
    body.append("speaker", $("speaker").value);
    body.append("mood", chosenMood());
    body.append("text", $("dialogue").value);
    body.append("consent", $("consent").checked);
    body.append("file", clip);
    const saved = await api("/api/recordings", { method: "POST", body });
    setClip(null);
    $("file").value = "";
    $("dialogue").value = "";
    $("clock").textContent = "0:00";
    $("mic").textContent = "Start recording";
    notice(`Saved a ${saved.mood} clip for ${saved.speaker}.`);
    await refresh();
  });
};

// Importing a folder

for (const button of document.querySelectorAll("[data-browse]")) {
  button.onclick = () => attempt(button, async () => {
    const { folder } = await api("/api/choose-folder", { method: "POST" });
    if (folder) $(button.dataset.browse).value = folder;
  });
}

$("import-form").onsubmit = (event) => {
  event.preventDefault();
  attempt($("import"), async () => {
    $("import-result").textContent = "Adding...";
    let report;
    try {
      report = await api("/api/import", { json: { folder: $("folder").value, consent: $("import-consent").checked } });
    } catch (error) {
      $("import-result").textContent = "";
      throw error;
    }
    $("import-result").replaceChildren(
      `Added ${clips(report.added)}.${report.already_present ? ` ${clips(report.already_present)} were already here.` : ""}`,
      ...(report.problems.length ? [
        ` ${report.problems.length} could not be added. Fix these and add the folder again:`,
        el("ul", {}, ...report.problems.map((p) => el("li", { textContent: `Line ${p.row}, ${p.file || "no file"}: ${p.reason}` }))),
      ] : []));
    await refresh();
  });
};

// Training

$("link-form").onsubmit = (event) => {
  event.preventDefault();
  attempt($("link"), async () => {
    $("link-result").textContent = "Comparing the files...";
    try {
      const report = await api("/api/link", { json: { folder: $("link-folder").value } });
      $("link-result").textContent = `Linked ${clips(report.linked)}.${report.copies_left ? ` No original was found there for ${clips(report.copies_left)}, so the app kept its own.` : ""}`;
    } catch (error) {
      $("link-result").textContent = "";
      throw error;
    }
    await refresh();
  });
};

$("train-speaker").onchange = drawTrain;
for (const id of ["range-from", "range-to", "pick-mood"]) $(id).oninput = drawTrain;
$("which").onchange = drawTrain;
$("engine").onchange = drawTrain;

let lastTicked = null;
$("picker").onclick = ({ target, shiftKey }) => {
  if (target.type !== "checkbox") return;
  const boxes = [...$("picker").querySelectorAll("input")];
  const [a, b] = [boxes.indexOf(target), shiftKey ? boxes.indexOf(lastTicked) : -1];
  tick(b < 0 ? [target] : boxes.slice(Math.min(a, b), Math.max(a, b) + 1), target.checked);
  lastTicked = target;
};
$("pick-all").onclick = () => tick($("picker").querySelectorAll("input"), true);
$("pick-none").onclick = () => tick($("picker").querySelectorAll("input"), false);
document.querySelectorAll("[name=device]").forEach((radio) => { radio.onchange = drawTrain; });

function approveCloud(plan) {
  const details = [
    `Uploads ${clips(plan.recordings)} by ${plan.speaker} (${plan.upload_mb} MB) and what they say to RunPod, a computer rental company.`,
    `Spends at most US$${(plan.max_cost ?? plan.budget).toFixed(2)}. The GPU controller reserves this first and enforces it.`,
    ...(plan.gpu ? [`Uses ${plan.gpu} at US$${plan.price_per_hour.toFixed(2)} an hour, for up to ${plan.max_minutes} minutes.`] : []),
    "The rented computer and everything on it are deleted when training ends.",
    "The GPU controller on this computer keeps its own copy of the recordings and the voice until you delete it.",
  ];
  $("cloud-details").replaceChildren(...details.map((textContent) => el("li", { textContent })));
  $("cloud-agree").checked = false;
  $("cloud-ok").disabled = true;
  return ask($("cloud-dialog"));
}

function ask(dialog) {
  dialog.returnValue = "";
  dialog.showModal();
  return new Promise((resolve) => { dialog.onclose = () => resolve(dialog.returnValue === "ok"); });
}

const confirmations = [$("cloud-prepaid"), $("cloud-watchdog")];
confirmations.forEach((box) => { box.onchange = () => { $("cloud-start-ok").disabled = !confirmations.every((b) => b.checked); }; });

$("cloud-start").onclick = () => attempt($("cloud-start"), async () => {
  confirmations.forEach((box) => { box.checked = false; });
  $("cloud-start-ok").disabled = true;
  if (!(await ask($("cloud-start-dialog")))) return;
  notice("Starting, then running the safety check. This can take a minute or two...");
  await api("/api/cloud/start", { json: { prepaid_without_auto_pay: true, accept_watchdog_on_this_computer: true } });
  await refresh();
  notice("Cloud training is on. Nothing is rented until you approve a run.");
});

$("cloud-stop").onclick = () => attempt($("cloud-stop"), async () => {
  await api("/api/cloud/stop", { method: "POST" });
  await refresh();
  notice("Cloud training is off.");
});
$("cloud-agree").onchange = () => { $("cloud-ok").disabled = !$("cloud-agree").checked; };

$("train-form").onsubmit = (event) => {
  event.preventDefault();
  attempt($("start-training"), async () => {
    const device = document.querySelector("[name=device]:checked").value;
    const request = { speaker: $("train-speaker").value, device, engine: $("engine").value || null };
    const s = trainSpeaker();
    const used = chosenRecordings(s);
    if (used.length < s.count) request.recording_ids = used.map((r) => r.id);
    if (device === "runpod") {
      request.budget = Number($("budget").value);
      if (!(await approveCloud(await api("/api/cloud-plan", { json: request })))) return;
      request.approved = true;
    }
    await api("/api/train", { json: request });
    notice("");
  }).then(refresh).catch((error) => notice(error.message, true));
};

$("finish-training").onclick = () => attempt($("finish-training"), () => api("/api/train/finish", { method: "POST" }));

$("cancel-training").onclick = () => {
  if (!confirm("Throw away everything this training has learned? To keep it, press Stop and keep the voice so far instead.")) return;
  attempt($("cancel-training"), () => api("/api/train/cancel", { method: "POST" }));
};

// Speaking

$("speak-speaker").onchange = drawSpeak;
$("speak-version").onchange = drawSpeak;

/** Generate speech, passing what is happening and for how long to `show` every second. */
async function say(body, show) {
  const started = Date.now();
  let message = "Getting ready...";
  show(message);
  const timer = setInterval(async () => {
    show(`${message} ${clock(Math.round((Date.now() - started) / 1000))}`);
    const now = await api("/api/speak/progress").catch(() => ({}));
    message = now.message || message;
  }, 1000);
  try {
    return await api("/api/speak", { json: body });
  } finally {
    clearInterval(timer);
  }
}

$("speak-form").onsubmit = (event) => {
  event.preventDefault();
  attempt($("talk"), async () => {
    $("compare").disabled = true;
    try {
      const speaker = $("speak-speaker").value;
      const mood = document.querySelector("[name=speak-mood]:checked").value;
      const body = { speaker, mood, text: $("speech").value, version: Number($("speak-version").value) };
      const { url } = await say(body, (message) => { $("talk").textContent = message; });
      $("spoken").src = url;
      $("download").href = url;
      $("download").download = `${speaker} ${mood}.wav`;
      $("result").hidden = false;
      $("spoken").play().catch(() => {}); // Autoplay may be blocked; the controls still work.
    } finally {
      $("talk").textContent = "Make it talk";
      $("compare").disabled = false;
    }
  });
};

/** The same line from the newest voice of every engine, one after another: the graphics card holds one at a time. */
$("compare").onclick = () => {
  if (!$("speak-form").reportValidity()) return;
  attempt($("compare"), async () => {
    const speaker = $("speak-speaker").value;
    const mood = document.querySelector("[name=speak-mood]:checked").value;
    const text = $("speech").value;
    const newest = new Map(state.speakers.find((s) => s.name === speaker).models.map((m) => [m.engine, m]));
    const rows = [...newest.values()].map((model) => {
      const status = el("span", { textContent: "Waiting..." });
      return { model, status, row: el("li", {}, el("b", { textContent: `${engineTitle(model.engine)} (version ${model.version})` }), status) };
    });
    $("comparison-title").textContent = `${speaker}, ${mood}`;
    $("comparison-list").replaceChildren(...rows.map(({ row }) => row));
    $("comparison").hidden = false;
    $("talk").disabled = true;
    try {
      for (const { model, status, row } of rows) {
        if (!model.moods.includes(mood)) {
          status.textContent = "This voice doesn't have this mood.";
          continue;
        }
        try {
          const { url, seconds: took } = await say({ speaker, mood, text, version: model.version }, (message) => { status.textContent = message; });
          status.textContent = `Took ${took} seconds`;
          row.append(el("audio", { controls: true, src: url }));
        } catch (error) {
          status.textContent = error.message;
        }
      }
    } finally {
      $("talk").disabled = false;
    }
  });
};

refresh().catch((error) => notice(error.message, true)).finally(watchJob);

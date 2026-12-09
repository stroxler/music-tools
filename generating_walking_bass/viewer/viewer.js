"use strict";

const $ = id => document.getElementById(id);
const { Accidental, Formatter, Renderer, Stave, StaveNote, Voice } = globalThis.Vex?.Flow ?? {};
const names = ["c", "db", "d", "eb", "e", "f", "gb", "g", "ab", "a", "bb", "b"];
const preview = {
  label: "Hand-written preview",
  clips: [[36, 38, 39, 40, 41, 45, 43, 42, 43, 46, 45, 44, 43, 39, 38, 37]],
  description: "Four hand-written bars to try the player. Choose a demo to hear generated notes.",
};
const catalog = globalThis.WALKING_BASS_DEMOS ?? {};
const demo = new URLSearchParams(location.search).get("demo");
let collections = [];

function midi(pitch) {
  return Number.isInteger(pitch) && pitch >= 0 && pitch < 128;
}

function validClips(value) {
  return Array.isArray(value) && value.length > 0 && value.length <= 256 &&
    value.every(clip => Array.isArray(clip) && [16, 32, 128, 129].includes(clip.length) && clip.every(midi));
}

function readBundle(value) {
  const chart = value?.chart ?? [];
  if (!Array.isArray(chart) || chart.length > 129 || !chart.every(chord =>
    typeof chord?.label === "string" &&
    (chord.voicing === undefined || (Array.isArray(chord.voicing) && chord.voicing.length <= 12 && chord.voicing.every(midi))))) {
    throw new Error("invalid chord chart");
  }
  if (!Array.isArray(value?.collections) || !value.collections.length || value.collections.length > 64) {
    throw new Error("expected a nonempty collections array");
  }
  return value.collections.map(entry => {
    if (typeof entry?.label !== "string" || !validClips(entry.clips)) {
      throw new Error("expected a setting label and MIDI clips");
    }
    const useChart = entry.with_chart !== false && chart.length > 0;
    if (useChart && !entry.clips.every(clip => clip.length === chart.length)) {
      throw new Error("chart and clip must have the same number of beats");
    }
    return {
      label: entry.label, clips: entry.clips, chart: useChart ? chart : [],
      description: typeof entry.description === "string" ? entry.description : "",
      clipNotes: Array.isArray(entry.clip_notes) ? entry.clip_notes : [],
      practice: Array.isArray(entry.practice) && entry.practice.length === 33 && entry.practice.every(s => typeof s === "string") ? entry.practice : [],
    };
  });
}

function key(pitch) {
  const written = pitch + 12; // Double bass is written an octave above sounding pitch.
  return `${names[written % 12]}/${Math.floor(written / 12) - 1}`;
}

function options(element, labels) {
  element.replaceChildren(...labels.map((label, i) => new Option(label, String(i))));
}

function setting() {
  return collections[Number($("model").value)];
}

function renderScore(score, pitches, chart) {
  const renderer = new Renderer(score, Renderer.Backends.SVG);
  const rows = [];
  let height = 0;
  for (let offset = 0; offset < pitches.length; offset += 16) {
    const notes = pitches.slice(offset, offset + 16).map(pitch => {
      const [name, octave] = key(pitch).split("/");
      return Number(octave) * 7 + "cdefgab".indexOf(name[0]);
    });
    // Extend the view for ledger lines, including unplayably high model guesses.
    const top = Math.max(18, (Math.max(...notes) - 26) * 5 - 20); // A3 is the top line.
    const bottom = Math.max(0, (18 - Math.min(...notes)) * 5 - 25); // G2 is the bottom line.
    rows.push(height + top);
    height += 120 + top + bottom;
  }
  renderer.resize(833, height);
  const context = renderer.getContext();
  const ink = getComputedStyle(score).color;
  context.setFillStyle(ink).setStrokeStyle(ink);
  for (let offset = 0; offset < pitches.length; offset += 4) {
    const bar = offset / 4;
    const column = bar % 4;
    const barWidth = column === 0 ? 222 : 190;
    const x = column === 0 ? 12 : 234 + (column - 1) * 190;
    const y = rows[Math.floor(bar / 4)];
    const stave = new Stave(x, y, barWidth);
    if (column === 0) stave.addClef("bass");
    if (bar === 0) stave.addTimeSignature("4/4");
    stave.setContext(context).draw();
    const notes = pitches.slice(offset, offset + 4).map(pitch => new StaveNote({
      keys: [key(pitch)], clef: "bass", duration: "q", auto_stem: true,
    }));
    const voice = new Voice({ num_beats: notes.length, beat_value: 4 }).addTickables(notes);
    Accidental.applyAccidentals([voice], "C"); // Reset the accidentals each bar.
    new Formatter().joinVoices([voice]).formatToStave([voice], stave);
    voice.draw(context, stave);
    context.save();
    context.setFont("sans-serif", 12, "bold");
    for (let beat = 0; beat < notes.length; beat++) {
      const index = offset + beat;
      const chord = chart[index];
      if (chord && (beat === 0 || chord.label !== chart[index - 1]?.label)) {
        context.fillText(chord.label, notes[beat].getAbsoluteX() - 4, y + 26);
      }
    }
    context.restore();
  }
}

function draw() {
  stop();
  const { clips, chart, description, clipNotes } = setting();
  const clipIndex = Number($("clip").value);
  const pitches = clips[clipIndex];
  const note = typeof clipNotes[clipIndex] === "string" ? clipNotes[clipIndex] : "";
  $("model-description").textContent = description;
  $("clip-description").textContent = note;
  $("clip-description").hidden = !note;
  $("setting-note").hidden = !(description || note);
  $("chords").disabled = chart.length === 0;
  $("pitches").textContent = `${Math.floor(pitches.length / 4)} bars${pitches.length === 129 ? " + next downbeat" : ""} · MIDI ${pitches.join(", ")}`;
  const score = $("score");
  score.replaceChildren();
  try {
    renderScore(score, pitches, chart);
  } catch (error) {
    console.error(error);
    score.textContent = "Notation could not load. You can still play the clip or open the MIDI pitch list below.";
  }
}

function modelChanged() {
  const { clips, practice } = setting();
  const previousClip = Number($("clip").value);
  options($("clip"), clips.map((_, i) => `Clip ${i + 1}`));
  if (Number.isInteger(previousClip) && previousClip >= 0 && previousClip < clips.length) {
    $("clip").value = String(previousClip); // Keep matched clip numbers when changing settings.
  }
  const guide = $("practice-guide");
  guide.hidden = !practice.length;
  if (practice.length) {
    const blocks = [];
    let start = 0;
    const last = practice.length - 1;
    for (let end = 1; end <= last; end++) {
      if (end !== last && practice[end] === practice[start]) continue;
      blocks.push(`${end - start === 1 ? end : `${start + 1}–${end}`}: ${practice[start]}`);
      start = end;
    }
    guide.textContent = `Practice by bar: ${blocks.join(" · ")}. Next downbeat: ${practice[last]}.`;
  }
  draw();
}

function show(settings, title, intro) {
  collections = settings;
  $("demo-title").textContent = title;
  $("demo-intro").textContent = intro;
  options($("model"), settings.map(({ label }) => label));
  modelChanged();
}

function stop() {
  globalThis.stopBass?.();
  $("stop").disabled = true;
}

async function play() {
  const rate = Number($("tempo").value);
  const bpm = Number.isFinite(rate) && rate >= 40 && rate <= 260 ? rate : 175;
  const octave = $("octave").checked ? 12 : 0;
  const { clips, chart } = setting();
  const pitches = clips[Number($("clip").value)].map(pitch => pitch + octave);
  $("stop").disabled = false;
  await playBass(pitches, bpm, $("sound").value, stop, $("chords").checked ? chart : []);
}

$("files").addEventListener("change", async event => {
  const files = Array.from(event.target.files);
  const settings = [];
  const results = [];
  let title;
  let intro;
  for (const file of files) {
    try {
      if (file.size > 2_000_000) throw new Error("exceeds the 2 MB limit");
      const json = JSON.parse(await file.text());
      const bundle = Array.isArray(json) ? {
        title: file.name, collections: [{ label: file.name.replace(/-samples\.json$/, ""), clips: json }],
      } : json;
      settings.push(...readBundle(bundle));
      results.push(file.name);
      title = bundle.title;
      intro = bundle.intro;
    } catch (error) {
      results.push(`${file.name}: ${error.message}`);
    }
  }
  if (settings.length) {
    show(settings, files.length === 1 && typeof title === "string" ? title : "Loaded samples",
      files.length === 1 && typeof intro === "string" ? intro : "Files are read on this device only.");
    $("save-demo").hidden = true;
    $("demo-source").hidden = true;
  }
  $("status").textContent = `${settings.length} settings loaded. ${results.join(" · ")}`;
});
$("model").addEventListener("change", modelChanged);
$("clip").addEventListener("change", draw);
$("play").addEventListener("click", () => play().catch(error => {
  stop();
  $("status").textContent = `Could not play audio: ${error.message}`;
}));
$("stop").addEventListener("click", stop);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);

const demoSelect = $("demo");
const chosen = Object.hasOwn(catalog, demo) ? catalog[demo] : null;
const local = {
  collections: globalThis.NOODLING_SAMPLES?.length ? globalThis.NOODLING_SAMPLES : [preview],
  chart: globalThis.NOODLING_CHART ?? [],
};
if (local.collections[0]?.label === preview.label) local.collections = [preview];
try {
  show(readBundle(chosen ?? local), chosen?.title ?? "Walking Bass Lab", chosen?.intro ?? $("demo-intro").textContent);
  $("status").textContent = demo && !chosen ? "This demo was not found. Choose a demo from the menu." : "Choose a setting and clip, then press Play.";
} catch (error) {
  show(readBundle({ collections: [preview] }), "Walking Bass Lab", "The selected data could not be loaded.");
  $("status").textContent = error.message;
}
if (Object.keys(catalog).length) {
  demoSelect.replaceChildren(new Option("Local samples / preview", ""),
    ...Object.entries(catalog).map(([slug, entry]) => new Option(entry.title, slug)));
  demoSelect.value = chosen ? demo : "";
  $("demo-picker").hidden = false;
  demoSelect.addEventListener("change", () => { location.search = demoSelect.value ? `?demo=${demoSelect.value}` : ""; });
}
if (chosen) {
  $("demo-code").href = chosen.source;
  $("demo-source").hidden = false;
  $("demo-curves").hidden = demo !== "training";
  const save = $("save-demo");
  save.hidden = false;
  save.addEventListener("click", () => {
    const href = URL.createObjectURL(new Blob([JSON.stringify(chosen, null, 2)], { type: "application/json" }));
    const link = document.createElement("a");
    link.href = href;
    link.download = `${demo}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(href), 1000);
  });
}

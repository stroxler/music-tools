"use strict";

const bank = globalThis.NOODLING_SOUNDFONTS ?? {};
let audioContext;
let active = null;
let request = 0;
const decodedNotes = new Map();

function stopBass() {
  request++;
  if (active) {
    window.clearTimeout(active.timer);
    active.output.disconnect();
    active = null;
  }
}

function sampleFor(instrument, pitch) {
  const anchor = Math.max(24, Math.min(84, 3 * Math.round(pitch / 3)));
  const encoded = bank[instrument]?.[anchor];
  if (!encoded || Math.abs(pitch - anchor) > 5) return Promise.resolve(null);
  const key = `${instrument}:${anchor}`;
  if (!decodedNotes.has(key)) {
    const bytes = Uint8Array.from(atob(encoded), char => char.charCodeAt(0));
    decodedNotes.set(key, audioContext.decodeAudioData(bytes.buffer).catch(() => null));
  }
  return decodedNotes.get(key).then(buffer => buffer ? {buffer, rate: 2 ** ((pitch - anchor) / 12)} : null);
}

async function playBass(pitches, bpm, instrument, onEnd, chart = []) {
  stopBass();
  const ticket = request;
  audioContext ??= new AudioContext();
  await audioContext.resume();
  const samples = await Promise.all(pitches.map(pitch => sampleFor(instrument, pitch)));
  if (ticket !== request) return false;
  const output = audioContext.createGain();
  output.gain.value = 0.72;
  const shelf = audioContext.createBiquadFilter();
  shelf.type = "highshelf";
  shelf.frequency.value = 180;
  shelf.gain.value = 5;
  shelf.connect(output).connect(audioContext.destination);
  const beat = 60 / bpm;
  const now = audioContext.currentTime + 0.04;
  pitches.forEach((pitch, index) => {
    const start = now + index * beat;
    const end = start + beat * 0.97;
    const envelope = audioContext.createGain();
    const sample = samples[index];
    const source = sample ? audioContext.createBufferSource() : audioContext.createOscillator();
    if (sample) {
      source.buffer = sample.buffer;
      source.playbackRate.value = sample.rate;
    } else {
      // A short bright pulse makes edge notes audible if an MP3 is unavailable.
      source.type = "triangle";
      source.frequency.value = 440 * 2 ** ((pitch - 69) / 12);
    }
    envelope.gain.setValueAtTime(0.0001, start);
    envelope.gain.exponentialRampToValueAtTime(sample ? 0.85 : 0.38, start + 0.006);
    envelope.gain.setTargetAtTime(0.0001, end - Math.min(0.06, beat * 0.18), 0.015);
    source.connect(envelope).connect(shelf);
    source.start(start);
    source.stop(end);
  });
  for (let i = 0; i < pitches.length && i < chart.length; i++) {
    if (i % 4 !== 0 && chart[i].label === chart[i - 1].label) continue;
    const on = now + i * beat;
    let end = i + 1;
    while (end < Math.min(pitches.length, chart.length) && end % 4 && chart[end].label === chart[i].label) end++;
    const off = now + end * beat;
    for (const pitch of chart[i].voicing ?? []) {
      const tone = audioContext.createOscillator();
      const gain = audioContext.createGain();
      tone.type = "triangle";
      tone.frequency.value = 440 * 2 ** ((pitch - 69) / 12);
      gain.gain.setValueAtTime(0.0001, on);
      gain.gain.exponentialRampToValueAtTime(0.045, on + 0.008);
      gain.gain.exponentialRampToValueAtTime(0.0001, off);
      tone.connect(gain).connect(output);
      tone.start(on);
      tone.stop(off);
    }
  }
  const timer = window.setTimeout(() => {
    stopBass();
    onEnd();
  }, (now - audioContext.currentTime + pitches.length * beat + 0.03) * 1000);
  active = {output, timer};
  return true;
}

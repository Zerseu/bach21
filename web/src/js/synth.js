// A small violin synthesizer and the player that schedules it: gui/synth.py and the built-in part of
// gui/playback.py, for the Web Audio API of the browser.
//
// The sound is made as in the GUI: a bowed-string tone read from a wavetable per pitch (harmonic k at
// strength 1/k, shaped by the resonances of a violin body), a short bow attack with a little noise,
// accents on the beats, vibrato that sets in after a moment, and a stereo hall reverb of about 1.2 s.
// Each note is rendered as a small buffer when it is due and handed to the browser to play at its exact
// time; the reverb is the browser's ConvolverNode with the same impulse response as the GUI's; and the
// GUI's soft limiter, tanh, is a WaveShaperNode. The random numbers of the sound (vibrato rates, noise)
// come from a generator of their own, so the sound is the same at every playback, though not bit for bit
// the GUI's.
//
// Browsers only allow sound after the user has done something on the page, so the audio context is
// made on the first Play (or the first note clicked), never before.

const RELEASE = 0.09;              // seconds a note takes to die away after the bow stops
const VIBRATO_DELAY = 0.15;        // seconds before vibrato starts, then it fades in over VIBRATO_RAMP
const VIBRATO_RAMP = 0.30;
const VIBRATO_DEPTH = 0.0085;      // +-0.85% in frequency, about 15 cents
const REVERB_SECONDS = 1.3;
const DRY = 0.55;                  // level of the direct sound
const WET = 0.30;                  // level of the reverb
const TABLE_SIZE = 4096;           // samples per wavetable cycle
const TICKS_PER_BAR = 32;
const LOOKAHEAD = 1.0;             // seconds of notes scheduled ahead, as the GUI queues 1 s of sound
const SCHEDULE_INTERVAL = 100;     // milliseconds between two scheduling rounds
const LIMIT_DRIVE = 3.0;           // the limiter's curve covers tanh over -3 .. 3 (beyond that tanh is ~1)

/** A small seeded random generator (mulberry32) for the sound; uniform in [0, 1). */
function generator(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal numbers from a uniform generator (Box-Muller). */
function normal(random) {
  let u = 0;
  while (u === 0) u = random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * random());
}

export function frequency(midi) {
  return 440 * 2 ** ((midi - 69) / 12);
}

/** Relative strength the violin body gives to a partial at frequency f (Hz): synth.body_response. */
function bodyResponse(f) {
  const octave = Math.log2(Math.max(f, 1.0));
  let gain = 0.35;
  for (const [center, height, width] of [[280, 0.6, 0.18], [450, 0.9, 0.25], [1000, 0.3, 0.30], [2800, 0.75, 0.45]]) {
    gain += height * Math.exp(-0.5 * ((octave - Math.log2(center)) / width) ** 2);
  }
  gain /= 1 + (f / 4500.0) ** 4;          // bridge and air roll off the top
  gain *= 1 - Math.exp(-((f / 180.0) ** 2));  // nothing much below the G string
  return gain;
}

const tables = new Map();

/** One cycle of the tone at this pitch (root mean square 0.3, plus a wrap-around sample). */
function wavetable(midi) {
  if (tables.has(midi)) return tables.get(midi);
  const f0 = frequency(midi);
  const count = Math.max(1, Math.floor(9000 / f0));
  const random = generator(7);              // fixed phases, so every note is alike
  const amplitudes = [], phases = [];
  for (let k = 1; k <= count; k++) {
    amplitudes.push(bodyResponse(k * f0) / k);
    phases.push(random() * 2 * Math.PI);
  }
  const cycle = new Float32Array(TABLE_SIZE + 1);
  let energy = 0;
  for (let i = 0; i < TABLE_SIZE; i++) {
    const t = i / TABLE_SIZE;
    let value = 0;
    for (let k = 0; k < count; k++) value += amplitudes[k] * Math.sin(2 * Math.PI * (k + 1) * t + phases[k]);
    cycle[i] = value;
    energy += value * value;
  }
  const scale = 0.3 / Math.sqrt(energy / TABLE_SIZE);
  for (let i = 0; i < TABLE_SIZE; i++) cycle[i] *= scale;
  cycle[TABLE_SIZE] = cycle[0];
  tables.set(midi, cycle);
  return cycle;
}

/** One bowed note lasting `seconds` (onset to the next onset), with its release: synth.render_note. */
export function renderNote(midi, seconds, accent, seed, rate) {
  const bowed = Math.max(seconds * 0.97, seconds - 0.03, 0.02);   // a hair of separation between notes
  const n = Math.floor((bowed + RELEASE) * rate);
  const out = new Float32Array(n);
  const random = generator(seed);
  const vibratoRate = 5.5 + (random() * 0.6 - 0.3);
  const vibratoPhase = random() * 2 * Math.PI;
  const table = wavetable(midi);
  const f0 = frequency(midi);
  const attack = Math.min(Math.max(seconds * 0.25, 0.012), 0.06);
  let phase = 0;
  let previousNoise = normal(random);
  for (let i = 0; i < n; i++) {
    const t = i / rate;
    // Vibrato: fades in after a delay.
    const ramp = Math.min(Math.max((t - VIBRATO_DELAY) / VIBRATO_RAMP, 0), 1);
    const wobble = ramp * Math.sin(2 * Math.PI * vibratoRate * t + vibratoPhase);
    phase += (f0 * (1 + VIBRATO_DEPTH * wobble)) / rate;
    phase -= Math.floor(phase);
    // Read the wavetable at the running phase, with linear interpolation.
    const position = phase * TABLE_SIZE;
    const index = Math.floor(position);
    const fraction = position - index;
    const tone = table[index] * (1 - fraction) + table[index + 1] * fraction;
    // Bow envelope: raised-cosine attack, a slight fade while bowing, quick release.
    let envelope = t < attack ? 0.5 - 0.5 * Math.cos(Math.PI * Math.min(t / attack, 1)) : 1.0;
    envelope *= 1 - 0.08 * Math.min(t / Math.max(bowed, 0.5), 1);
    const after = t - bowed;
    if (after > 0) envelope *= Math.exp(-after / (RELEASE / 4));
    envelope *= 1 + 0.07 * wobble;          // vibrato also wobbles the loudness
    // Bow noise at the start: differenced (high-passed) noise that dies in about 20 ms.
    const noise = normal(random);
    const scratch = 0.025 * (noise - previousNoise) * Math.exp(-t / 0.02);
    previousNoise = noise;
    out[i] = accent * (tone * envelope + scratch);
  }
  return out;
}

/** The two impulse responses of a small hall (left, right): synth.reverb_spectra before the FFT. */
function reverbResponse(context) {
  const rate = context.sampleRate;
  const n = Math.floor(REVERB_SECONDS * rate);
  const buffer = context.createBuffer(2, n, rate);
  const random = generator(11);
  const smoothing = Math.max(1, Math.round(6 * rate / 32000));      // the GUI's 6 samples at 32 kHz
  for (let side = 0; side < 2; side++) {
    const raw = new Float32Array(n);
    for (let i = 0; i < n; i++) raw[i] = normal(random) * Math.exp(-6.9 * (i / rate) / 1.2);   // -60 dB after 1.2 s
    // Darker than white noise: a moving average.
    const tail = new Float32Array(n);
    let sum = 0;
    for (let i = 0; i < n; i++) {
      sum += raw[i];
      if (i >= smoothing) sum -= raw[i - smoothing];
      tail[i] = sum / smoothing;
    }
    tail.fill(0, 0, Math.floor(0.012 * rate));                       // 12 ms before the room answers
    for (let k = 0; k < 6; k++) {                                     // first echoes
      const delay = 0.008 + random() * 0.052;
      const gain = 0.5 - 0.06 * k;
      tail[Math.floor(delay * rate) + Math.round(side * 37 * rate / 32000)] += gain * 8;
    }
    let energy = 0;
    for (let i = 0; i < n; i++) energy += tail[i] * tail[i];
    const scale = 1 / Math.sqrt(energy);
    const channel = buffer.getChannelData(side);
    for (let i = 0; i < n; i++) channel[i] = tail[i] * scale;
  }
  return buffer;
}

/**
 * Plays notes with the synthesizer. callbacks: position(index) when a note starts sounding, finished()
 * when playback ends (also when stopped), failed(message).
 */
export class Player {
  constructor(callbacks) {
    this.callbacks = callbacks;
    this.context = null;
    this.volume = 0.8;
    this.session = null;
    this.request = 0;                 // counts calls of play(), so that a newer call wins over an older one
    this.waiting = false;             // a play() is waiting for the audio context to wake up
  }

  get supported() {
    return typeof window !== 'undefined' && !!(window.AudioContext || window.webkitAudioContext);
  }

  get playing() {
    return this.session !== null;
  }

  /** Makes (or wakes) the audio context and the chain: notes -> dry and reverb -> limiter -> speakers. */
  async ensureContext() {
    if (!this.context) {
      const Context = window.AudioContext || window.webkitAudioContext;
      this.context = new Context({ latencyHint: 'playback' });
      const context = this.context;
      this.input = context.createGain();                 // every note goes in here
      const dry = context.createGain();
      dry.gain.value = DRY;
      const reverb = context.createConvolver();
      reverb.normalize = false;
      reverb.buffer = reverbResponse(context);
      const wet = context.createGain();
      wet.gain.value = WET;
      const drive = context.createGain();
      drive.gain.value = 1 / LIMIT_DRIVE;                // the shaper's input runs from -1 to 1
      const limiter = context.createWaveShaper();
      const curve = new Float32Array(4097);
      for (let i = 0; i < curve.length; i++) curve[i] = Math.tanh(((i / 2048) - 1) * LIMIT_DRIVE) * (32000 / 32768);
      limiter.curve = curve;
      limiter.oversample = '2x';
      this.master = context.createGain();
      this.master.gain.value = this.volume;
      this.input.connect(dry).connect(drive);
      this.input.connect(reverb).connect(wet).connect(drive);
      drive.connect(limiter).connect(this.master).connect(context.destination);
    }
    if (this.context.state === 'suspended') await this.context.resume();
    return this.context;
  }

  setVolume(volume) {
    this.volume = volume;
    if (this.master) this.master.gain.setTargetAtTime(volume, this.context.currentTime, 0.02);
  }

  /** Starts playing notes[start:] (Note objects) at a tempo in quarter notes per minute. */
  async play(notes, start = 0, quarterNotesPerMinute = 96) {
    this.stop();
    const request = ++this.request;
    // Whoever asked for playback is told "finished" on every way out, so that its Play button never
    // stays on "Stop" for music that did not start.
    if (!this.supported || start >= notes.length) {
      if (!this.supported) this.callbacks.failed('This browser cannot play sound (it has no Web Audio).');
      this.callbacks.finished();
      return;
    }
    let context;
    this.waiting = true;
    try {
      context = await this.ensureContext();
    } catch (error) {
      this.waiting = false;
      this.callbacks.failed(`The browser did not allow sound: ${error.message}`);
      this.callbacks.finished();
      return;
    }
    // Waking the audio context takes a moment. If stop() or another play() was called meanwhile, this
    // call gives up: stop() has already reported "finished" for it (see there).
    if (request !== this.request) return;
    this.waiting = false;
    const secondsPerTick = 60 / quarterNotesPerMinute / 8;
    // The onsets: (time from the start, note index, MIDI or null, seconds, accent).
    const onsets = [];
    let tick = notes.slice(0, start).reduce((sum, note) => sum + note.ticks, 0);   // for the accents
    let time = 0;
    for (let index = start; index < notes.length; index++) {
      const note = notes[index];
      const seconds = note.ticks * secondsPerTick;
      const inBar = tick % TICKS_PER_BAR;
      const accent = inBar === 0 ? 1.12 : (inBar % 8 === 0 ? 1.04 : 0.95);
      onsets.push({ time, index, midi: note.midi, seconds, accent });
      tick += note.ticks;
      time += seconds;
    }
    const session = {
      onsets, end: time, next: 0, shown: -1, sources: new Set(),
      begin: context.currentTime + 0.12,     // a moment to render the first notes
      timer: null, frame: null,
    };
    this.session = session;
    this.schedule(session);
    session.timer = setInterval(() => this.schedule(session), SCHEDULE_INTERVAL);
    const follow = () => {
      if (this.session !== session) return;
      this.follow(session);
      session.frame = requestAnimationFrame(follow);
    };
    session.frame = requestAnimationFrame(follow);
  }

  /** Renders and schedules the notes that start within the next LOOKAHEAD seconds. */
  schedule(session) {
    const context = this.context;
    const now = context.currentTime - session.begin;
    // In a tab in the background the browser may run this only once a second or less: look further ahead.
    const ahead = document.hidden ? 4 * LOOKAHEAD : LOOKAHEAD;
    while (session.next < session.onsets.length && session.onsets[session.next].time < now + ahead) {
      const onset = session.onsets[session.next++];
      if (onset.midi === null) continue;
      const samples = renderNote(onset.midi, onset.seconds, onset.accent, onset.index * 7919 + onset.midi, context.sampleRate);
      const buffer = context.createBuffer(1, samples.length, context.sampleRate);
      buffer.copyToChannel(samples, 0);
      const source = context.createBufferSource();
      source.buffer = buffer;
      source.connect(this.input);
      source.start(Math.max(context.currentTime, session.begin + onset.time));
      session.sources.add(source);
      source.onended = () => session.sources.delete(source);
    }
  }

  /** Moves the highlight to the note that is sounding now, and ends playback after the last one. */
  follow(session) {
    const context = this.context;
    const latency = context.outputLatency || context.baseLatency || 0;
    const now = context.currentTime - session.begin - latency;
    let current = session.shown;
    while (current + 1 < session.onsets.length && session.onsets[current + 1].time <= now) current++;
    if (current !== session.shown && current >= 0) {
      session.shown = current;
      this.callbacks.position(session.onsets[current].index);
    }
    if (now > session.end + RELEASE + 0.05) this.stop();      // the reverb rings on by itself
  }

  /** Stops at once, with a 30 ms fade so that it does not click. */
  stop() {
    this.request++;                   // a play() still waiting for the audio context gives up
    const session = this.session;
    if (!session) {
      if (this.waiting) {             // stopped before the first note: that playback is over too
        this.waiting = false;
        this.callbacks.finished();
      }
      return;
    }
    this.session = null;
    clearInterval(session.timer);
    cancelAnimationFrame(session.frame);
    const context = this.context;
    if (session.sources.size) {
      const fade = context.createGain();
      // Reroute what is sounding through a fade, then let it go.
      for (const source of session.sources) {
        try {
          source.disconnect();
          source.connect(fade);
          source.stop(context.currentTime + 0.04);
        } catch (error) { /* already ended */ }
      }
      fade.gain.setValueAtTime(1, context.currentTime);
      fade.gain.linearRampToValueAtTime(0, context.currentTime + 0.03);
      fade.connect(this.input);
    }
    this.callbacks.finished();
  }

  /** Plays one note briefly, when a key or a note is clicked (not during playback). */
  async preview(midi, milliseconds = 350) {
    if (midi === null || !this.supported || this.playing) return;
    try {
      const context = await this.ensureContext();
      const samples = renderNote(midi, milliseconds / 1000, 1.0, midi, context.sampleRate);
      const buffer = context.createBuffer(1, samples.length, context.sampleRate);
      buffer.copyToChannel(samples, 0);
      const source = context.createBufferSource();
      source.buffer = buffer;
      source.connect(this.input);
      source.start();
    } catch (error) { /* no sound: nothing to preview */ }
  }
}

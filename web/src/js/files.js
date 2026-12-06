// The files of a composition, made in the browser: MIDI, MusicXML and the JSON record of how it was made,
// the same three files the GUI writes (gui/models.write_files), and reading a seed phrase back from them.
//
// The GUI lets music21 write MIDI and MusicXML. Music21 is not available in a web page, so both are
// written here directly. The MusicXML follows the engraving on the page (engraving.buildEvents): the
// same bars, tied notes, accidentals, beams and stem directions, so the score that a notation program
// opens looks like the one on the paper. The JSON record has the GUI's layout, so a record saved here can
// be opened as a seed phrase by the GUI, and the other way round.

import { BAR, BASE_NAMES, buildEvents, chooseClef, BASS } from './engraving.js';
import { decode } from './vocab.js';

const DIVISIONS_PER_QUARTER = 8;       // MusicXML divisions = ticks (32nd notes)
const MIDI_TICKS_PER_QUARTER = 480;
const VIOLIN_PROGRAM = 40;              // General MIDI instrument 41 (violin), counted from 0
const VELOCITY = 88;

// ----- MIDI

function variableLength(value) {
  const bytes = [value & 0x7f];
  while ((value >>= 7) > 0) bytes.unshift((value & 0x7f) | 0x80);
  return bytes;
}

function chunk(type, data) {
  const length = data.length;
  return [...type].map((c) => c.charCodeAt(0)).concat([length >>> 24, (length >>> 16) & 255, (length >>> 8) & 255, length & 255], data);
}

function text(meta, value) {
  const bytes = [...new TextEncoder().encode(value)];
  return [0xff, meta, ...variableLength(bytes.length), ...bytes];
}

/**
 * A standard MIDI file (format 1): a tempo track with the tempo, 4/4 and the title, and a violin track
 * with the notes. tokens are note tokens; tempo in quarter notes per minute.
 */
export function midiFile(tokens, tempo, title = '') {
  const microsecondsPerQuarter = Math.round(60000000 / tempo);
  const conductor = [
    0, ...text(0x03, title || 'bach21'),
    0, 0xff, 0x51, 0x03, (microsecondsPerQuarter >>> 16) & 255, (microsecondsPerQuarter >>> 8) & 255, microsecondsPerQuarter & 255,
    0, 0xff, 0x58, 0x04, 4, 2, 24, 8,                       // 4/4, a click every quarter
    0, 0xff, 0x2f, 0x00,
  ];
  const track = [0, ...text(0x03, 'Violin'), 0, 0xc0, VIOLIN_PROGRAM];
  const perTick = MIDI_TICKS_PER_QUARTER / 8;
  let waiting = 0;                                          // MIDI ticks since the last event
  for (const token of tokens) {
    const note = decode(token);
    const length = note.ticks * perTick;
    if (note.midi === null) {
      waiting += length;
      continue;
    }
    track.push(...variableLength(waiting), 0x90, note.midi, VELOCITY);
    track.push(...variableLength(length), 0x80, note.midi, 0);
    waiting = 0;
  }
  track.push(...variableLength(waiting), 0xff, 0x2f, 0x00);
  const header = [0, 1, 0, 2, MIDI_TICKS_PER_QUARTER >>> 8, MIDI_TICKS_PER_QUARTER & 255];   // format 1, 2 tracks
  return new Uint8Array([...chunk('MThd', header), ...chunk('MTrk', conductor), ...chunk('MTrk', track)]);
}

// ----- MusicXML

function escapeXml(value) {
  return String(value).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

const ACCIDENTALS = { '-2': 'flat-flat', '-1': 'flat', 0: 'natural', 1: 'sharp', 2: 'double-sharp' };

/**
 * The composition as a MusicXML 4.0 score (partwise): one violin part in 4/4, with the title page's texts
 * and the tempo. tokens are note tokens.
 */
export function musicXml(tokens, tempo, { title = '', subtitle = '', credit = '', tempoText = '' } = {}) {
  const notes = tokens.map(decode);
  const midis = notes.filter((n) => n.midi !== null).map((n) => n.midi);
  const clef = chooseClef(midis);
  const [events, groups] = buildEvents(notes, clef);
  // Beam values per event and level: begin, continue, end, or a hook to one side.
  const beams = new Map();
  for (const group of groups) {
    const members = group.map((i) => events[i]);
    const levels = Math.max(...members.map((e) => e.flags));
    group.forEach((i, k) => {
      const values = [];
      for (let level = 0; level < levels; level++) {
        if (members[k].flags <= level) break;
        const left = k > 0 && members[k - 1].flags > level;
        const right = k + 1 < members.length && members[k + 1].flags > level;
        if (left && right) values.push('continue');
        else if (right) values.push('begin');
        else if (left) values.push('end');
        else values.push(k === 0 ? 'forward hook' : 'backward hook');
      }
      beams.set(i, values);
    });
  }
  const lines = [];
  const out = (line) => lines.push(line);
  out('<?xml version="1.0" encoding="UTF-8" standalone="no"?>');
  out('<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">');
  out('<score-partwise version="4.0">');
  if (title) out(`  <work><work-title>${escapeXml(title)}</work-title></work>`);
  out('  <identification>');
  if (credit) out(`    <creator type="composer">${escapeXml(credit)}</creator>`);
  out(`    <encoding><software>bach21 web page</software><encoding-date>${new Date().toISOString().slice(0, 10)}</encoding-date></encoding>`);
  out('  </identification>');
  if (subtitle) out(`  <credit page="1"><credit-type>subtitle</credit-type><credit-words>${escapeXml(subtitle)}</credit-words></credit>`);
  out('  <part-list><score-part id="P1"><part-name>Violin</part-name>');
  out(`    <score-instrument id="P1-I1"><instrument-name>Violin</instrument-name></score-instrument>`);
  out(`    <midi-instrument id="P1-I1"><midi-channel>1</midi-channel><midi-program>${VIOLIN_PROGRAM + 1}</midi-program></midi-instrument>`);
  out('  </score-part></part-list>');
  out('  <part id="P1">');
  let bar = -1;
  events.forEach((event, i) => {
    if (event.bar !== bar) {
      if (bar >= 0) out('    </measure>');
      bar = event.bar;
      out(`    <measure number="${bar + 1}">`);
      if (bar === 0) {
        const sign = clef === BASS ? '<sign>F</sign><line>4</line>' : '<sign>G</sign><line>2</line>';
        out(`      <attributes><divisions>${DIVISIONS_PER_QUARTER}</divisions><key><fifths>0</fifths></key>`
          + `<time><beats>4</beats><beat-type>4</beat-type></time><clef>${sign}</clef></attributes>`);
        out('      <direction placement="above"><direction-type>'
          + (tempoText ? `<words font-weight="bold">${escapeXml(tempoText)}</words></direction-type><direction-type>` : '')
          + `<metronome><beat-unit>quarter</beat-unit><per-minute>${tempo}</per-minute></metronome></direction-type>`
          + `<sound tempo="${tempo}"/></direction>`);
      }
    }
    const parts = ['      <note>'];
    if (event.rest) {
      parts.push(event.base === 0 && event.ticks === BAR ? '<rest measure="yes"/>' : '<rest/>');
    } else {
      const note = notes[event.token];
      const pitch = note.pitch;
      parts.push(`<pitch><step>${pitch.letter}</step>${pitch.alter ? `<alter>${pitch.alter}</alter>` : ''}<octave>${pitch.octave}</octave></pitch>`);
    }
    parts.push(`<duration>${event.ticks}</duration>`);
    if (event.continued && !event.rest) parts.push('<tie type="stop"/>');
    if (event.tiedToNext) parts.push('<tie type="start"/>');
    parts.push('<voice>1</voice>');
    parts.push(`<type>${BASE_NAMES[event.base]}</type>`);
    for (let d = 0; d < event.dots; d++) parts.push('<dot/>');
    if (!event.rest && event.accidental !== null) parts.push(`<accidental>${ACCIDENTALS[event.accidental]}</accidental>`);
    if (event.hasStem) parts.push(`<stem>${event.stemUp ? 'up' : 'down'}</stem>`);
    (beams.get(i) || []).forEach((value, level) => parts.push(`<beam number="${level + 1}">${value}</beam>`));
    const ties = [];
    if (event.continued && !event.rest) ties.push('<tied type="stop"/>');
    if (event.tiedToNext) ties.push('<tied type="start"/>');
    if (ties.length) parts.push(`<notations>${ties.join('')}</notations>`);
    parts.push('</note>');
    out(parts.join(''));
  });
  if (bar >= 0) out('    </measure>');
  else out('    <measure number="1"><attributes><divisions>8</divisions></attributes></measure>');
  out('  </part>');
  out('</score-partwise>');
  return lines.join('\n') + '\n';
}

// ----- the JSON record and seed files

/** The record of a composition, with the GUI's keys (gui/models.write_files). */
export function jsonRecord(composition) {
  const settings = composition.settings;
  return JSON.stringify({
    model: composition.model.record,
    settings: {
      length: settings.length, variation: settings.variation, temperature: settings.temperature,
      rhythm_temperature: settings.rhythmTemperature, tempo: settings.tempo, include_seed: settings.includeSeed,
    },
    seed: composition.seed,
    generated: composition.generated,
    stopped_early: composition.stopped,
  }, null, 1) + '\n';
}

/**
 * Seed tokens from a file the user opened: a JSON record (its seed phrase) or a text file of tokens
 * separated by spaces, such as note_output.txt. gui/models.read_seed_file. Throws an Error with a
 * readable message when the file is neither.
 */
export function readSeedText(name, content) {
  if (name.toLowerCase().endsWith('.json')) {
    let record;
    try {
      record = JSON.parse(content);
    } catch (error) {
      throw new Error('This JSON file cannot be read.');
    }
    const seed = record && typeof record === 'object' && !Array.isArray(record) ? record.seed : null;
    if (!Array.isArray(seed)) throw new Error('This JSON file is not the record of a bach21 composition: it has no seed phrase.');
    return seed.map(String);
  }
  return content.split(/\s+/).filter(Boolean);
}

/** File names as the GUI makes them: bach-violin_variation7_20261206-101502 (plus the extension). */
export function fileStem(model, variation, date = new Date()) {
  const pad = (n) => String(n).padStart(2, '0');
  const stamp = `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-`
    + `${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`;
  const variant = model.variant ? `-${model.variant}` : '';
  return `${model.composer}-${model.folder}${variant}_variation${variation}_${stamp}`;
}

/** Hands a file to the browser to save. */
export function download(data, name, type) {
  const blob = new Blob([data], { type });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}


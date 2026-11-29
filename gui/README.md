# bach21 GUI

A window for composing with a trained bach21 model. You choose a model, write a short seed phrase on a
staff, and the model continues it. The result appears as engraved sheet music while it is being
written, is saved as MIDI and MusicXML, and can be played back note by note.

![The bach21 window: the seed phrase editor above, the composition below](screenshot.png)

## Starting it

**Windows:** double-click **`gui\step 4 - run_gui.bat`**. It uses the project's virtual environment
(the one `step 1 - setup_venv.bat` creates; it runs that step itself if needed) and, the first time,
installs the GUI's only extra package into it:
PySide6, about 80 MB. The GUI then opens maximized, without a console window.

**Any system**, from the project folder:

```bash
pip install -r requirements.txt -r gui/requirements.txt
python gui/bach21_gui.py           # or: python -m gui
```

You need a trained model first: run `step 2 - train_bach_violin.bat` (or `python train.py bach violin`).

## The window

- **Model** (top). Every trained note model under `bach21data/` is listed: one per composer and
  instrument folder, plus variants such as `note_model_plain.torch`, shown as "(plain)". The facts
  next to it say how many notes (tokens) the model knows, its pitch range, its held-out loss and how
  many notes it looks back.
- **Seed phrase** (top right). The staff where you write the beginning of the piece. It opens with
  the phrase you wrote last time, or with a phrase of real music from the training data.
- **Compose** (left). How long the continuation is and how it is sampled; see [Composing](#composing).
- **Composition** (bottom right). The finished piece on paper, your seed phrase in Prussian blue and
  the model's notes in brown ink, under a title page worded like Bach's own ("à Violino solo, senza
  Basso"), with the tempo as an Italian word and a metronome mark.

The look follows Bach's autograph of the works for solo violin (1720), the music this model learned
from: a walnut desk, laid paper with brown iron-gall ink, Prussian blue (a pigment first made in
Berlin in Bach's lifetime) for the notes you wrote, and gilt for actions and for the note that is
selected or playing. The music sits in a page-wide column in the middle, as on a real sheet.

## Writing the seed phrase

The editor only lets you write notes the model knows. Each note is a token of the model's vocabulary,
a pitch together with a length, and the model has not seen every pitch with every length. A note it
does not know is drawn in red while you point at it, its piano key is greyed out, and if you try to
add it anyway the line under the staff says why and which lengths that pitch does have.

There are two ways of working:

- **Writing** (no note selected). New notes go to the caret, the blinking line. The note value
  buttons set the length of the next note.
- **Changing a note.** Click a note, or step to it with the arrow keys. The piano keys, the arrow
  keys and the note value buttons now change that note. Esc returns to writing.

With the mouse:

| Action | Effect |
| --- | --- |
| Click on the staff | Adds a note at that pitch, where you click. Shift-click adds a sharp, Ctrl-click a flat. |
| Click a piano key | Adds that note at the caret, or gives the selected note that pitch. |
| Click a note | Selects it. Drag it up or down to change its pitch. |
| Right-click a note | Delete it, or turn it into a rest. |
| Note value buttons | Whole to 32nd, then one or two dots, then **Other lengths** for lengths written as tied notes (some exist only for rests). The rest button adds a rest of the current length. |
| Ctrl + mouse wheel | Zoom the staff (also works on the composition). |

With the keyboard (click the staff first):

| Key | While writing | With a note selected |
| --- | --- | --- |
| A to G | Adds that note, in the octave closest to the previous note | Adds it after the selected note |
| 0 or R | Adds a rest | Turns the note into a rest |
| 2 3 4 5 6 7 | Length of the next note: 32nd, 16th, eighth, quarter, half, whole | Changes its length |
| . | Dot, double dot, none | The same, for the note |
| ↑ ↓ | Moves the last note up or down a semitone (with Ctrl an octave), skipping pitches the model does not know at that length | Moves the selected note |
| ← → | Selects the note before or after the caret | Steps through the notes |
| Home, End | Caret to the start or the end | |
| Backspace, Delete | Removes the note before or after the caret | Removes the note |
| Space | Plays the seed phrase | |
| Ctrl+Z, Ctrl+Y | Undo, redo | |

**Inspire me** replaces the seed phrase with 16 notes of real music from the model's training data.
**Open…** takes the seed phrase of an earlier composition (its `.json` file) or a file of tokens such as
`note_output.txt`. The seed phrase can hold as many notes as the model looks back (128); the model
only ever sees that many.

## Composing

| Setting | Meaning |
| --- | --- |
| Length | How many notes and rests the model writes after the seed phrase (1000 at first; the window remembers your last choice). |
| Variation | The random seed. The same model, seed phrase, settings and variation give the same piece; **Random** picks another one. It also names the piece: Fantasia No. 7. |
| Tempo | Quarter notes per minute, for playback and for the files. |
| Melody | Temperature for choosing the pitch. Lower stays closer to the key, higher takes bolder turns. |
| Rhythm | Temperature for choosing rests and lengths. Lower repeats the same note values, higher varies them. |
| Put the seed phrase in the files | With it off, the files hold only the model's notes. |

**Compose** (or Ctrl+Enter) starts the model; the notes appear on the paper as they are written, and
the button turns into **Stop**. Stopping keeps what was written so far. The model samples the pitch
and the length of each note separately, with the two temperatures above (see `rhythm_temperature` in
[docs/configuration.md](../docs/configuration.md)). The defaults, 0.8 and 1.0, are those of `config.ini`;
[docs/results.md](../docs/results.md) shows what other values do to the music.

**Use the ending as seed phrase** copies the last two bars of the composition into the editor, so the
next Compose writes what comes after them.

## Files

Every composition is saved at once, by default in `gui/output/` (ignored by git; **Change folder…**
picks another one), as three files named after the model, the variation and the time:

- `bach-violin_variation7_20261129-151502.mid`, the MIDI file;
- `....musicxml`, for MuseScore or any other score editor (always a violin part in treble clef, in 4/4,
  as `generate.py` writes it);
- `....json`, a record of how it was made: the model, the settings, the seed phrase and the new tokens.

The links under **Files** open them with the program your system uses for them, or show them in the
folder.

## Playback

On Windows, **Play** plays the music with a violin sound, and the note that is sounding is
highlighted on the paper. Click a note first to start there, or double-click a note to play from it
at once. The seed phrase has its own Play button, and clicking a piano key or writing a note sounds
it briefly.

**Sound** (bottom left) chooses what plays the notes:

- **Built-in synthesizer** (the default) is the GUI's own violin sound (`synth.py`), played through
  the speakers like any other sound of Windows. It needs nothing else, so it works wherever the
  computer's sound works.
- **Windows default** and the other entries are the MIDI outputs Windows has: its MIDI synthesizer
  (the Microsoft GS Wavetable Synth), other synthesizers, MIDI keyboards and interfaces. The GUI sends
  them the notes, and they make the sound. On some computers Windows cannot open its own MIDI
  synthesizer ("undefined external error"); the GUI then says so under the list and plays with the
  built-in synthesizer instead.

The list is read again each time it opens, so a device connected later shows up. The choice is
remembered by name. Choosing an entry, even the same one again, opens it anew and plays a short note.

On other systems live playback is not available; open the MIDI file instead.

## How it works

The GUI does not change how models are trained or sampled. It uses the same code as `generate.py`:

- `model.Worker.continuation(prompt, length)` continues a given list of tokens one token at a time
  (`generate.py` uses it too, with a prompt taken from the corpus);
- `data.write_score` writes the MIDI and MusicXML files, here with the chosen tempo.

A model is loaded with the network shape stored in its file (which music-aware layers it has, its
width), so it still loads after `config.ini` changed. The sampling settings come from the window.

| File | What it does |
| --- | --- |
| `step 4 - run_gui.bat` | Windows launcher: sets up the environment and starts the GUI without a console |
| `bach21_gui.py`, `__main__.py`, `app.py` | Start the application, set up fonts, style and an error dialog |
| `main_window.py` | The window: model list, compose settings, background loading and composing, playback |
| `seed_editor.py` | The seed phrase editor: staff, note values, piano keyboard, editing rules and undo |
| `score_view.py` | The composition on paper, with live updates and playback highlight |
| `engraving.py` | Music engraving: bars, ties, beams, accidentals, stems, line breaks, in staff spaces |
| `render.py` | Draws the engraved music with the Bravura font |
| `vocab.py` | Reads a model's vocabulary as pitches and lengths, and says what it allows |
| `models.py` | Finds and loads models, composes, writes the files |
| `playback.py` | Live playback on Windows: streaming the synthesizer's sound, MIDI outputs, and the note-by-note player; `python -m gui.playback` lists the outputs and plays a scale |
| `synth.py` | The built-in violin synthesizer (numpy): string, body resonances, vibrato, bow attack, reverb |
| `theme.py` | Colours, fonts and the style sheet |
| `fonts/`, `icons/` | Bundled fonts (with their licences) and small interface icons |
| `tests/` | Tests of the engraving, vocabulary, editing, synthesizer and playback logic (the Windows parts against a stand-in for Windows): `python -m unittest discover -s gui/tests -t .` |

The engraving follows common practice in a simplified form: 4/4 bars; lengths written as single
note values or tied ones; notes split and tied across barlines; eighths and shorter beamed within a
beat; accidentals valid to the end of the bar; stems away from the middle line; ledger lines; systems
justified to the page width.

## Fonts

The music is drawn with [Bravura](https://github.com/steinbergmedia/bravura) by Steinberg, the
wordmark uses the Fraktur UnifrakturMaguntia, and all other text is set in
[EB Garamond](https://github.com/octaviopardo/EBGaramond12), upright and italic. All are under the SIL
Open Font License 1.1; their licences are in `fonts/` (`OFL-EBGaramond.txt` covers both Garamond files).

## Troubleshooting

| Problem | What to do |
| --- | --- |
| "No trained model found" | Train one first: `step 2 - train_bach_violin.bat` or `python train.py bach violin`. |
| A model fails to load | It was saved by an older or a LoRA-tuned version whose settings no longer match. Train it again with `--retrain`. |
| Play is greyed out | Live playback needs Windows. Elsewhere, open the MIDI file instead. |
| Play does nothing, and a message names the sound output | Windows has no working sound output (none connected, or one that disappeared). Check the sound settings of Windows, then press Play again. |
| Play runs but there is no sound | Choose **Built-in synthesizer** under **Sound**. A MIDI loopback port is silent: it only passes the notes on to other programs. Check the Windows volume mixer too. |
| Still no sound | In a terminal in the project folder, run `python -m gui.playback` with the environment's Python (`%USERPROFILE%\.venvs\bach21\Scripts\python.exe`). It lists the outputs and plays a scale on the built-in synthesizer; add a MIDI output's name in quotes to try that one. |
| The window does not open from `step 4 - run_gui.bat` | Run `python gui\bach21_gui.py` with the environment's Python in a terminal to see the error. |

"""Tests of the web page (web/): its JavaScript against the Python it was ported from, and its build.

    python -m unittest discover -s web/tests -t .        (from the project folder)

The page runs in the visitor's browser, so its code is JavaScript (web/src/js), ported from the GUI's
Python. Its promise is to compose, engrave and save exactly what the GUI does. Most tests hold it to that
promise: Python makes the cases, a small script runs the page's own modules on them under Node.js
(https://nodejs.org), and the answers are compared, bit for bit where the GUI's answers are exact (random
numbers, drawn notes, sums) and to a stated tolerance where rounding may differ (the network's scores, the
engraving's coordinates). Without Node.js those tests are skipped: then check.html runs the same kind of
check in a browser (see web/README.md).

The engine tests make untrained networks with PyTorch, the same way gui/tests/test_program.py does, and
the file tests read what the page wrote with music21. The last test builds the whole page into a temporary
folder, which takes a minute or two; it is skipped while there is no trained model.
"""
import base64
import dataclasses
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')   # before Qt starts: draw into memory, not on a screen

import numpy as np  # noqa: E402

WEB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = os.path.dirname(WEB)
sys.path.insert(0, PROJECT)
sys.path.insert(1, WEB)

import build_web  # noqa: E402  (it puts the project folder first on the import path, as here)
from kernel import module  # noqa: E402

NODE = shutil.which('node')
needs_node = unittest.skipIf(NODE is None, 'Node.js is not installed, so the page\'s own code cannot run here')
JS = Path(WEB, 'src', 'js').as_uri() + '/'                 # where the scripts below import the page's modules from


def has_module(name: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(name) is not None


needs_torch = unittest.skipUnless(has_module('torch'), 'PyTorch is not installed')

# Notes of every kind for the engraving and the files: naturals, sharps and flats, ledger lines above and
# below, rests, and lengths from a 32nd note to a whole note, dotted ones included.
PITCHES = ['G3', 'A3', 'B3', 'C4', 'D4', 'E-4', 'F#4', 'G4', 'A4', 'B-4', 'B4', 'C5', 'C#5', 'D5', 'E5', 'F5',
           'G#5', 'A5', 'B5', 'C6', 'E6', 'A6']
LENGTHS = ['0.125', '0.25', '0.375', '0.5', '0.75', '1', '1.5', '2', '3', '4']
TOKENS = [f'{pitch}_{length}' for pitch in PITCHES for length in LENGTHS] + [f'RST_{length}' for length in LENGTHS]


def run_js(test: unittest.TestCase, script: str, data=None):
    """Runs a module script under Node.js and returns what it printed last, read as JSON.

    The script sees two constants: JS, the address of web/src/js/ (so it imports a module as
    `await import(JS + 'random.js')`), and DATA, the given data after a trip through JSON. Python floats
    survive that trip exactly, so float32 numbers arrive as the same float32 numbers.
    """
    with tempfile.TemporaryDirectory() as folder:
        data_path = os.path.join(folder, 'data.json')
        with open(data_path, 'wt', encoding='utf-8') as file:
            json.dump(data, file)
        script_path = os.path.join(folder, 'case.mjs')
        with open(script_path, 'wt', encoding='utf-8') as file:
            file.write(f'const JS = {json.dumps(JS)};\n'
                       'const { readFileSync } = await import("node:fs");\n'
                       f'const DATA = JSON.parse(readFileSync({json.dumps(data_path)}, "utf8"));\n')
            file.write(script)
        result = subprocess.run([NODE, script_path], capture_output=True, text=True, encoding='utf-8', timeout=600)
    if result.returncode != 0:
        test.fail(f'The script failed under Node.js:\n{result.stderr.strip()[-3000:]}')
    return json.loads(result.stdout.strip().splitlines()[-1])


# ----- the kernel and the model files, which need no Node.js to look at


class BuildPiecesTest(unittest.TestCase):
    """The pieces the build writes, checked in Python."""

    def test_the_kernel_is_a_webassembly_module_with_its_one_function(self):
        data = module()
        self.assertEqual(data[:8], b'\0asm\x01\0\0\0', 'magic number and version 1')
        self.assertIn(b'matvec', data)
        self.assertIn(b'memory', data)

    def test_a_model_file_holds_every_array_where_its_header_says(self):
        """write_model_file: the header's offsets, types and shapes lead to the very numbers of the engine file."""
        rng = np.random.default_rng(1)
        arrays = {'w_ih': rng.standard_normal((16, 8)).astype(np.float32),
                  'bias': rng.standard_normal(5).astype(np.float64),          # written as float32
                  'pitch_of': np.array([3, -1, 70, 2**20], dtype=np.int64),     # written as int32
                  'empty': np.zeros((0, 4), dtype=np.float32)}
        meta = {'hidden': 4, 'number_of_steps': 32, 'note': 'any settings of the engine'}
        with tempfile.TemporaryDirectory() as folder:
            engine_path = os.path.join(folder, 'model.npz')
            np.savez(engine_path, meta=json.dumps(meta), words=np.array(['C4_1', 'RST_1']), **arrays)
            path = os.path.join(folder, 'model.bin')
            build_web.write_model_file(engine_path, path)
            with open(path, 'rb') as file:
                content = file.read()
        magic = build_web.MODEL_MAGIC
        self.assertEqual(content[:len(magic)], magic)
        (length,) = struct.unpack_from('<I', content, len(magic))
        header = json.loads(content[len(magic) + 4:len(magic) + 4 + length])
        self.assertEqual(header['format'], build_web.MODEL_FORMAT)
        self.assertEqual(header['meta'], meta)
        self.assertEqual(set(header['arrays']), set(arrays), 'every array but the words, which the page gets elsewhere')
        for name, expected in arrays.items():
            entry = header['arrays'][name]
            self.assertEqual(entry['offset'] % build_web.ALIGN, 0, f'{name} starts at a multiple of {build_web.ALIGN} bytes')
            self.assertEqual(entry['shape'], list(expected.shape))
            kind = '<f4' if entry['dtype'] == 'float32' else '<i4'
            stored = np.frombuffer(content, dtype=kind, count=entry['length'], offset=entry['offset']).reshape(expected.shape)
            np.testing.assert_array_equal(stored, expected.astype(kind), err_msg=name)
        self.assertEqual(header['arrays']['bias']['dtype'], 'float32')
        self.assertEqual(header['arrays']['pitch_of']['dtype'], 'int32')

    def test_numbers_too_large_for_the_page_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            engine_path = os.path.join(folder, 'model.npz')
            np.savez(engine_path, meta='{}', table=np.array([2**40]))
            with self.assertRaisesRegex(build_web.BuildError, 'table'):
                build_web.write_model_file(engine_path, os.path.join(folder, 'model.bin'))

    def test_an_unknown_placeholder_stops_the_build(self):
        self.assertEqual(build_web.fill('<p>{{A}} and {{B}}</p>', {'A': '1', 'B': '2'}), '<p>1 and 2</p>')
        with self.assertRaisesRegex(build_web.BuildError, 'NEW'):
            build_web.fill('<p>{{A}} {{NEW}}</p>', {'A': '1'})

    def test_json_inside_the_page_cannot_end_its_script_element(self):
        text = build_web.json_for_html({'title': '</script><b>'})
        self.assertNotIn('</', text)
        self.assertEqual(json.loads(text), {'title': '</script><b>'})

    def test_the_site_settings_suit_search_engines(self):
        """web/site.ini as it is: an https address ending in a slash, a title that search results show in
        full (about 60 characters) and a description of the length they show (up to about 160)."""
        site = build_web.read_site()
        self.assertTrue(site['url'].startswith('https://') and site['url'].endswith('/'), site['url'])
        self.assertLessEqual(len(site['title']), 60, site['title'])
        self.assertTrue(70 <= len(site['description']) <= 160, f'{len(site["description"])} characters')
        self.assertRegex(site['language'], r'^[a-z]{2}(-[A-Z]{2})?$')

    def test_the_links_of_the_site_settings_are_read_line_by_line(self):
        """The "links" setting: one "Name | address" per line; anything else stops the build with the line."""
        self.assertEqual(build_web.read_links('\n  Home | https://example.org/\n\n  CV|https://example.org/cv/ \n'),
                         [('Home', 'https://example.org/'), ('CV', 'https://example.org/cv/')])
        self.assertEqual(build_web.read_links(''), [])
        for wrong in ('Home https://example.org/', 'Home | example.org', ' | https://example.org/'):
            with self.assertRaisesRegex(build_web.BuildError, 'links'):
                build_web.read_links(wrong)

    def test_the_fraktur_font_holds_the_names_set_in_it(self):
        """The page sets "bach21", "Bach 2.0" and "Bach 2.7" in Fraktur (the wordmark, the side heads of the
        research section, the film's title card); the font file is cut down to FRAKTUR_TEXT."""
        for name in ('bach21', 'Bach 2.0', 'Bach 2.7'):
            self.assertLessEqual(set(name), set(build_web.FRAKTUR_TEXT), name)

    def test_the_fingerprint_follows_the_contents(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'a.js').write_text('one')
            first = build_web.fingerprint(folder)
            self.assertEqual(build_web.fingerprint(folder), first)
            Path(folder, 'a.js').write_text('two')
            self.assertNotEqual(build_web.fingerprint(folder), first)


# ----- the page's code against the GUI's


@needs_node
class KernelTest(unittest.TestCase):
    """web/kernel.py writes valid WebAssembly that multiplies a matrix by a vector."""

    def test_the_kernel_multiplies_as_numpy_does(self):
        rng = np.random.default_rng(2)
        cases = []
        for rows, cols in ((1, 8), (5, 16), (7, 192), (768, 192)):
            matrix = rng.standard_normal((rows, cols)).astype(np.float32)
            vector = rng.standard_normal(cols).astype(np.float32)
            cases.append({'rows': rows, 'cols': cols, 'w': matrix.ravel().tolist(), 'x': vector.tolist()})
        script = '''
        const bytes = new Uint8Array(DATA.kernel);
        if (!WebAssembly.validate(bytes)) throw new Error('not valid WebAssembly');
        const memory = new WebAssembly.Memory({ initial: 64 });
        const { matvec } = new WebAssembly.Instance(new WebAssembly.Module(bytes), { env: { memory } }).exports;
        const results = DATA.cases.map(({ rows, cols, w, x }) => {
          const floats = new Float32Array(memory.buffer);
          floats.set(w, 0);
          floats.set(x, rows * cols);
          const y = rows * cols + cols;
          matvec(0, rows * cols * 4, y * 4, rows, cols);
          return Array.from(new Float32Array(memory.buffer, y * 4, rows));
        });
        console.log(JSON.stringify(results));
        '''
        results = run_js(self, script, {'kernel': list(module()), 'cases': cases})
        for case, got in zip(cases, results):
            matrix = np.array(case['w'], dtype=np.float64).reshape(case['rows'], case['cols'])
            expected = matrix @ np.array(case['x'], dtype=np.float64)
            # float32 sums in another order than NumPy's: they agree to float32's precision.
            np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5 * np.abs(matrix).sum(axis=1).max(),
                                       err_msg=f'{case["rows"]} x {case["cols"]}')


@needs_node
class RandomnessTest(unittest.TestCase):
    """js/random.js and js/sampling.js draw the very numbers NumPy draws: same seed, same piece."""

    def test_random_numbers_are_numpys(self):
        seeds = [0, 1, 7, 21, 2**31 - 1, 2**32 - 1]
        script = '''
        const { MT19937 } = await import(JS + 'random.js');
        console.log(JSON.stringify(DATA.map((seed) => { const r = new MT19937(seed); return Array.from({ length: 50 }, () => r.random()); })));
        '''
        for seed, got in zip(seeds, run_js(self, script, seeds)):
            self.assertEqual(got, np.random.RandomState(seed).random_sample(50).tolist(), f'seed {seed}')

    def test_choices_are_numpys(self):
        rng = np.random.default_rng(3)
        cases = []
        for size in (2, 5, 40, 834):
            p = rng.random(size) ** 4
            p /= p.sum()
            cases.append({'seed': int(rng.integers(2**32)), 'p': p.tolist()})
        script = '''
        const { MT19937 } = await import(JS + 'random.js');
        console.log(JSON.stringify(DATA.map(({ seed, p }) => { const r = new MT19937(seed); return Array.from({ length: 40 }, () => r.choice(p)); })));
        '''
        for case, got in zip(cases, run_js(self, script, cases)):
            state = np.random.RandomState(case['seed'])
            p = np.array(case['p'])
            self.assertEqual(got, [int(state.choice(len(p), p=p)) for _ in range(40)], f'{len(p)} choices')

    def test_sums_are_numpys_to_the_last_bit(self):
        """NumPy adds long arrays pairwise, in blocks of 128 with eight running sums; so does npSum, or a
        probability could differ in its last bit and, once in a while, a different note be drawn."""
        rng = np.random.default_rng(4)
        arrays = [(rng.standard_normal(n) * 10.0 ** rng.integers(-3, 4)).tolist() for n in (1, 7, 8, 9, 64, 127, 128, 129, 300, 1000, 4097)]
        script = '''
        const { npSum } = await import(JS + 'sampling.js');
        console.log(JSON.stringify(DATA.map((a) => npSum(Float64Array.from(a)))));
        '''
        for values, got in zip(arrays, run_js(self, script, arrays)):
            self.assertEqual(got, float(np.sum(np.array(values))), f'{len(values)} numbers')

    def test_the_same_notes_are_drawn_from_the_same_scores(self):
        """sample and sampleStaged against sampling.py, for every way the GUI draws: in stages (rest or note,
        pitch, length) and whole tokens, with and without nucleus sampling."""
        from gui.tests.test_program import WORDS
        from sampling import pitch_rows, sample, sample_staged
        rng = random.Random(5)
        token_pitch, rest_row = pitch_rows(WORDS)
        cases = []
        for n in range(80):
            scores = (np.random.default_rng(n).standard_normal(len(WORDS)) * rng.choice([0.5, 2.0, 6.0])).astype(np.float32)
            case = {'scores': scores.tolist(), 'seed': rng.randrange(2**32), 'temperature': rng.choice([0.5, 0.8, 1.0, 1.3]),
                    'rhythm': rng.choice([0.0, 0.5, 1.0, 1.5]), 'top_p': 0.9 if n % 4 == 0 else 1.0}
            np.random.seed(case['seed'])
            draws = []
            for _ in range(3):
                if case['rhythm'] > 0:
                    draws.append(sample_staged(scores[None, :], token_pitch, rest_row, case['temperature'], case['rhythm'], case['top_p']))
                else:
                    draws.append(sample(scores[None, :], case['temperature'], case['top_p']))
            case['expected'] = [[float(p), int(token)] for p, token in draws]
            cases.append(case)
        script = '''
        const { MT19937 } = await import(JS + 'random.js');
        const { pitchRows, sample, sampleStaged } = await import(JS + 'sampling.js');
        const rows = pitchRows(DATA.words);
        console.log(JSON.stringify(DATA.cases.map((c) => {
          const rng = new MT19937(c.seed), scores = Float32Array.from(c.scores);
          return Array.from({ length: 3 }, () => c.rhythm > 0
            ? sampleStaged(rng, scores, rows, c.temperature, c.rhythm, c.top_p) : sample(rng, scores, c.temperature, c.top_p));
        })));
        '''
        for n, (case, got) in enumerate(zip(cases, run_js(self, script, {'words': WORDS, 'cases': cases}))):
            self.assertEqual([token for _, token in got], [token for _, token in case['expected']], f'case {n}')
            for (p, _), (q, _) in zip(got, case['expected']):
                self.assertAlmostEqual(p, q, delta=1e-12, msg=f'case {n}')


@needs_node
@needs_torch
class EngineTest(unittest.TestCase):
    """js/engine.js and js/compose.js compute what gui/engine.py computes, with the WebAssembly kernel and
    without it (the page falls back to plain JavaScript in a browser without WebAssembly SIMD)."""

    OPTIONS = {
        'plain': {},
        'music-aware': dict(structured_embedding=True, pitch_relations=True, pattern_pointers=True, add_causal_attn=True),
        'tied weights': dict(tie_weights=True, pitch_relations=True),
        'LoRA': dict(lora_enable=True, lora_targets='ih,hh,out,emb', structured_embedding=True, pitch_relations=True),
    }

    SCRIPT = '''
    const { Engine } = await import(JS + 'engine.js');
    const { continuation } = await import(JS + 'compose.js');
    const kernel = Uint8Array.from(DATA.kernel);
    const results = {};
    for (const [name, c] of Object.entries(DATA.models)) {
      for (const useKernel of [true, false]) {
        const bytes = readFileSync(c.file);
        const engine = await Engine.create(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength), useKernel ? kernel : null);
        results[`${name}, ${useKernel ? 'WebAssembly' : 'JavaScript'}`] = {
          usesWebAssembly: engine.usesWebAssembly,
          scores: c.windows.map((w) => Array.from(engine.scores(w))),
          pieces: c.pieces.map((p) => [...continuation(engine, DATA.words, p.prompt, p.length,
            { variation: p.variation, temperature: p.temperature, rhythmTemperature: p.rhythm })]),
        };
      }
    }
    console.log(JSON.stringify(results));
    '''

    def test_scores_and_pieces_agree_with_the_numpy_engine(self):
        from gui import engine
        from gui.tests.test_program import WORDS, FakeWorker, random_network, windows
        with tempfile.TemporaryDirectory() as folder:
            models, expected = {}, {}
            for number, (name, options) in enumerate(self.OPTIONS.items()):
                engine_path = os.path.join(folder, f'{number}{engine.EXTENSION}')
                engine.export_engine(FakeWorker(random_network(number, **options), WORDS), engine_path)
                build_web.write_model_file(engine_path, os.path.join(folder, f'{number}.bin'))
                reference = engine.Engine.load(engine_path)
                ids = windows(random.Random(number))
                pieces, outcomes = [], []
                for variation, temperature, rhythm in ((1, 0.8, 1.0), (5, 1.1, 0.0)):
                    prompt = ['C5_0.5', 'D5_0.25', 'RST_0.25', 'G5_1', 'E-5_0.25'][:2 + variation % 4]
                    reference.c.update(temperature=temperature, rhythm_temperature=rhythm)
                    engine.seed(variation)
                    outcomes.append([WORDS.index(token) for token in reference.continuation(prompt, 60)])
                    pieces.append({'prompt': [WORDS.index(token) for token in prompt], 'length': 60,
                                   'variation': variation, 'temperature': temperature, 'rhythm': rhythm})
                models[name] = {'file': os.path.join(folder, f'{number}.bin'), 'windows': ids, 'pieces': pieces}
                expected[name] = {'scores': [reference.scores(w) for w in ids], 'pieces': outcomes}
            results = run_js(self, self.SCRIPT, {'kernel': list(module()), 'words': WORDS, 'models': models})
        for key, result in results.items():
            name, way = key.split(', ')
            self.assertEqual(result['usesWebAssembly'], way == 'WebAssembly', key)
            for window, got, want in zip(models[name]['windows'], result['scores'], expected[name]['scores']):
                scale = max(1.0, float(np.abs(want).max()))
                self.assertLess(float(np.abs(np.array(got) - want).max()), 1e-4 * scale, f'{key}, window {window}')
            self.assertEqual(result['pieces'], expected[name]['pieces'], f'{key}: the same notes as the GUI')


@needs_node
class EngravingTest(unittest.TestCase):
    """js/engraving.js places every symbol where gui/engraving.py does, for whole pieces and for pieces
    that grow note by note (as while composing), on the treble clef and the bass clef."""

    SCRIPT = '''
    const { layout, extendLayout, layoutPage, BASS } = await import(JS + 'engraving.js');
    const { decode } = await import(JS + 'vocab.js');
    const dump = (page) => ({
      systems: page.systems.map((s) => ({ width: s.width, first: s.firstToken, end: s.endToken, top: s.top,
        bottom: s.bottom, contentEnd: s.contentEnd, continues: s.continues, y: s.y,
        glyphs: s.glyphs.map((g) => [g.name, g.x, g.y, g.token]),
        lines: s.lines.map((l) => [l.x1, l.y1, l.x2, l.y2, l.width, l.token]),
        beams: s.beams.map((b) => [b.x1, b.y1, b.x2, b.y2, b.token]),
        ties: s.ties.map((t) => [t.x1, t.x2, t.y, t.below, t.token]),
        boxes: Object.fromEntries([...s.boxes].map(([k, b]) => [String(k), [b.left, b.right, b.top, b.bottom, b.headX, b.headY]])) })),
      height: page.height, clef: page.clef.glyph });
    console.log(JSON.stringify(DATA.map((c) => {
      const notes = c.tokens.map(decode);
      const page = layout(notes, c.width, c.bass ? BASS : null, c.final, c.trailing);
      layoutPage(page);
      const result = { layout: dump(page), steps: [] };
      if (c.cuts) {
        const grown = layout(notes.slice(0, c.first), c.width, c.bass ? BASS : null, false);
        for (const cut of c.cuts) {
          const keep = extendLayout(grown, notes.slice(0, cut), c.width);
          layoutPage(grown);
          result.steps.push({ keep, layout: dump(grown) });
        }
      }
      return result;
    })));
    '''

    @staticmethod
    def dump(page) -> dict:
        """A layout as plain data, with the same names as the script's dump."""
        systems = []
        for s in page.systems:
            systems.append({'width': s.width, 'first': s.first_token, 'end': s.end_token, 'top': s.top, 'bottom': s.bottom,
                            'contentEnd': s.content_end, 'continues': s.continues, 'y': s.y,
                            'glyphs': [[g.name, g.x, g.y, g.token] for g in s.glyphs],
                            'lines': [[l.x1, l.y1, l.x2, l.y2, l.width, l.token] for l in s.lines],
                            'beams': [[b.x1, b.y1, b.x2, b.y2, b.token] for b in s.beams],
                            'ties': [[t.x1, t.x2, t.y, t.below, t.token] for t in s.ties],
                            'boxes': {str(k): [b.left, b.right, b.top, b.bottom, b.head_x, b.head_y] for k, b in s.boxes.items()}})
        return {'systems': systems, 'height': page.height, 'clef': page.clef.glyph}

    def assert_same(self, want, got, path: str):
        """Numbers may differ in the last bits (the two languages round some sums differently); everything
        else, the symbols' names, the order and the number of symbols, must be identical."""
        if isinstance(want, bool) or not isinstance(want, (int, float)):
            if isinstance(want, dict):
                self.assertEqual(set(want), set(got), path)
                for key in want:
                    self.assert_same(want[key], got[key], f'{path}.{key}')
            elif isinstance(want, list):
                self.assertEqual(len(want), len(got), f'{path}: number of entries')
                for index, (a, b) in enumerate(zip(want, got)):
                    self.assert_same(a, b, f'{path}[{index}]')
            else:
                self.assertEqual(want, got, path)
        else:
            self.assertIsInstance(got, (int, float), path)
            self.assertAlmostEqual(want, got, delta=1e-9, msg=path)

    def test_layouts_are_the_guis(self):
        from gui.engraving import BASS, extend_layout, layout, layout_page
        from gui.vocab import decode
        rng = random.Random(6)
        cases, expected = [], []
        for n in range(48):
            if n % 3 == 0:                                   # a flowing line, as music mostly is
                start = rng.randrange(len(PITCHES) - 6)
                tokens = [f'{PITCHES[start + rng.randrange(6)]}_{rng.choice(["0.25", "0.25", "0.5", "1"])}' for _ in range(rng.choice([8, 40, 120]))]
            else:
                tokens = [rng.choice(TOKENS) for _ in range(rng.choice([1, 3, 20, 80, 160]))]
            case = {'tokens': tokens, 'width': rng.choice([None, 40.0, 75.5, 150.0, 210.0]), 'final': rng.choice([True, False]),
                    'trailing': rng.choice([0.0, 10.0]), 'bass': n % 7 == 0}
            clef = BASS if case['bass'] else None
            notes = [decode(token) for token in tokens]
            page = layout(notes, case['width'], clef, case['final'], case['trailing'])
            layout_page(page)
            want = {'layout': self.dump(page), 'steps': []}
            if case['width'] is not None and len(notes) > 7 and n % 2 == 0:
                case['first'] = max(1, len(notes) // 7)
                case['cuts'] = sorted(set(list(range(case['first'], len(notes), max(1, len(notes) // 5)))[1:] + [len(notes)]))
                grown = layout(notes[:case['first']], case['width'], clef, final_barline=False)
                for cut in case['cuts']:
                    keep = extend_layout(grown, notes[:cut], case['width'])
                    layout_page(grown)
                    want['steps'].append({'keep': keep, 'layout': self.dump(grown)})
            cases.append(case)
            expected.append(want)
        self.assertGreater(sum(1 for case in cases if 'cuts' in case), 5, 'enough growing pieces')
        for n, (want, got) in enumerate(zip(expected, run_js(self, self.SCRIPT, cases))):
            self.assert_same(want, got, f'case {n}')


@needs_node
class FilesTest(unittest.TestCase):
    """js/files.js: the MIDI and MusicXML files hold the notes of the piece, the JSON record is the GUI's,
    and seed files are read as the GUI reads them."""

    # Across bar lines (ties), with rests, sharps, flats, naturals after them, dots and a 32nd note.
    PIECE = ['E5_0.5', 'F#5_0.25', 'G5_0.25', 'A5_1.5', 'B-4_0.75', 'B4_0.25', 'RST_0.5', 'C#5_0.125', 'D5_0.375',
             'C5_3', 'G3_0.5', 'RST_4', 'A6_1', 'E-4_2', 'E4_0.25', 'RST_0.25', 'F4_1.5']

    def expected_notes(self):
        """(onset, length, MIDI number, spelling) of every note of PIECE, lengths in quarter notes."""
        from fractions import Fraction
        from music21 import pitch
        notes, time = [], Fraction(0)
        for token in self.PIECE:
            name, length = token.rsplit('_', 1)
            if name != 'RST':
                notes.append((time, Fraction(length), pitch.Pitch(name).midi, pitch.Pitch(name).nameWithOctave))
            time += Fraction(length)
        return notes, time

    def test_midi_and_musicxml_hold_the_notes_of_the_piece(self):
        from fractions import Fraction
        from music21 import converter, midi
        script = '''
        const { midiFile, musicXml } = await import(JS + 'files.js');
        const bytes = midiFile(DATA, 84, 'Fantasia No. 3');
        console.log(JSON.stringify({ midi: Buffer.from(bytes).toString('base64'),
          xml: musicXml(DATA, 84, { title: 'Fantasia No. 3', subtitle: 'à Violino solo', credit: 'bach21', tempoText: 'Andante' }) }));
        '''
        written = run_js(self, script, self.PIECE)
        notes, total = self.expected_notes()
        with tempfile.TemporaryDirectory() as folder:
            midi_path = os.path.join(folder, 'piece.mid')
            Path(midi_path).write_bytes(base64.b64decode(written['midi']))
            # The MIDI file read event by event, so that nothing is guessed: every note on and off.
            file = midi.MidiFile()
            file.open(midi_path)
            file.read()
            file.close()
            self.assertEqual(file.format, 1)
            self.assertEqual(file.ticksPerQuarterNote, 480)
            heard, programs = [], set()
            for track in file.tracks:
                now, sounding = 0, {}
                for event in track.events:
                    if event.isDeltaTime():
                        now += event.time
                    elif event.type == midi.ChannelVoiceMessages.PROGRAM_CHANGE:
                        programs.add(event.data)
                    elif event.type == midi.ChannelVoiceMessages.NOTE_ON and event.velocity > 0:
                        sounding[event.pitch] = now
                    elif event.type in (midi.ChannelVoiceMessages.NOTE_OFF, midi.ChannelVoiceMessages.NOTE_ON) and event.pitch in sounding:
                        start = sounding.pop(event.pitch)
                        heard.append((Fraction(start, 480), Fraction(now - start, 480), event.pitch))
            self.assertEqual(sorted(heard), [(onset, length, number) for onset, length, number, _ in notes])
            self.assertEqual(programs, {40}, 'a violin')
            tempi = converter.parse(midi_path).recurse().getElementsByClass('MetronomeMark')
            self.assertEqual([mark.number for mark in tempi][:1], [84])

            score = converter.parseData(written['xml'], format='musicxml')
            heads = [note for note in score.recurse().notes if not (note.tie and note.tie.type in ('continue', 'stop'))]
            self.assertEqual([(Fraction(note.getOffsetInHierarchy(score)).limit_denominator(64), note.pitch.midi,
                               note.pitch.nameWithOctave) for note in heads],
                             [(onset, number, spelling) for onset, _, number, spelling in notes])
            self.assertEqual(Fraction(score.highestTime).limit_denominator(64), total, 'the rests are there too')
            self.assertEqual(score.metadata.title, 'Fantasia No. 3')
            self.assertEqual([mark.number for mark in score.recurse().getElementsByClass('MetronomeMark')], [84])

    def test_the_record_has_the_guis_keys(self):
        from gui.models import Settings
        script = '''
        const { jsonRecord } = await import(JS + 'files.js');
        console.log(JSON.stringify(JSON.parse(jsonRecord(DATA))));
        '''
        composition = {'model': {'record': 'bach21data/bach/violin/note_model.torch'}, 'seed': ['C5_1'], 'generated': ['D5_1'],
                       'stopped': False, 'settings': {'length': 1, 'variation': 3, 'temperature': 0.8,
                                                      'rhythmTemperature': 1.0, 'tempo': 96, 'includeSeed': True}}
        record = run_js(self, script, composition)
        self.assertEqual(set(record), {'model', 'settings', 'seed', 'generated', 'stopped_early'})
        self.assertEqual(set(record['settings']), {field.name for field in dataclasses.fields(Settings)})
        self.assertEqual(record['model'], 'bach21data/bach/violin/note_model.torch')

    def test_seed_files_are_read_as_the_gui_reads_them(self):
        from gui.models import read_seed_file
        files = {'record.json': json.dumps({'seed': ['C5_1', 'RST_0.5'], 'generated': ['D5_1']}),
                 'tokens.txt': 'E5_0.25  F#5_0.25\nG5_1 \n', 'no seed.json': json.dumps({'generated': []}),
                 'broken.json': '{"seed": ['}
        script = '''
        const { readSeedText } = await import(JS + 'files.js');
        console.log(JSON.stringify(Object.entries(DATA).map(([name, text]) => {
          try { return readSeedText(name, text); } catch (error) { return null; }
        })));
        '''
        with tempfile.TemporaryDirectory() as folder:
            for (name, text), got in zip(files.items(), run_js(self, script, files)):
                path = os.path.join(folder, name)
                Path(path).write_text(text, encoding='utf-8')
                try:
                    want = read_seed_file(path)
                except ValueError:
                    want = None                               # refused by both
                self.assertEqual(got, want, name)


# ----- the whole page


@needs_torch
class PageBuildTest(unittest.TestCase):
    """The build of the page from the trained models, into a temporary folder (web/dist is left alone)."""

    @classmethod
    def setUpClass(cls):
        from gui.models import find_models
        if not find_models():
            raise unittest.SkipTest('There is no trained model yet (see "step 2 - train_bach_violin.bat").')
        cls.folder = tempfile.mkdtemp()
        with mock.patch.object(build_web, 'DIST', os.path.join(cls.folder, 'dist')), \
                mock.patch.object(build_web, 'BUILD', os.path.join(cls.folder, 'build')), \
                mock.patch.object(build_web, 'say', lambda *args: None):
            cls.target = build_web.build(check=NODE is not None)          # with Node.js it checks itself, too
        cls.page = Path(cls.target, 'index.html').read_text(encoding='utf-8')
        cls.site = build_web.read_site()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder, ignore_errors=True)

    def test_every_placeholder_is_filled_and_every_file_the_page_names_exists(self):
        import re
        self.assertNotIn('{{', self.page)
        names = set(re.findall(r'(?:href|src)="((?!https?:|#|data:|mailto:)[^"]+)"', self.page))
        self.assertTrue(any(name.endswith('main.js') for name in names), names)
        for name in names:
            path = Path(self.target, name.split('?')[0].split('#')[0])
            self.assertTrue(path.is_file() or (path / 'index.html').is_file(), f'{name} is named by the page but missing')

    def test_the_page_tells_search_engines_what_it_is(self):
        import html
        import re
        url = self.site['url']
        self.assertIn(f'<link rel="canonical" href="{html.escape(url)}">', self.page)
        self.assertIn(f'<title>{html.escape(self.site["title"])}</title>', self.page)
        self.assertIn(f'<meta name="description" content="{html.escape(self.site["description"])}">', self.page)
        self.assertIn(f'<html lang="{self.site["language"]}"', self.page)
        self.assertIn('property="og:image"', self.page)
        self.assertEqual(len(re.findall(r'<h1[ >]', self.page)), 1, 'one main heading')
        structured = re.search(r'<script type="application/ld\+json">(.*?)</script>', self.page, re.S)
        data = json.loads(structured.group(1))
        self.assertEqual((data['@type'], data['url']), ('WebApplication', url))
        sitemap = Path(self.target, 'sitemap.xml').read_text(encoding='utf-8')
        self.assertIn(f'<loc>{html.escape(url)}</loc>', sitemap)
        self.assertIn('noindex', Path(self.target, 'check.html').read_text(encoding='utf-8'))
        if self.site['index']:
            self.assertNotIn('noindex', self.page)
        if self.site['author']:
            self.assertIn(f'<meta name="author" content="{html.escape(self.site["author"])}">', self.page)
            self.assertEqual(data['author']['name'], self.site['author'])

    def test_the_research_section_is_marked_up_for_readers_and_search_engines(self):
        """The lower part: its headings in order, in-page links that lead somewhere, the papers as structured
        data that parses, and the links of web/site.ini at the foot of the page."""
        import html
        import re
        headings = re.findall(r'<h([23])[^>]*>(.*?)</h\1>', self.page, re.S)
        outline = [(level, re.sub(r'<[^>]+>|\s+', ' ', text).strip()) for level, text in headings]
        names = [text for _, text in outline]
        for name in ('About bach21', 'How to use it', 'How it works', 'The research behind bach21', 'Papers'):
            self.assertIn(name, names)
        generations = [text for level, text in outline if level == '3' and re.match(r'\d{4} ', text)]
        self.assertEqual([text.split(' ', 1)[1].strip() for text in generations], ['Bach 2.0', 'Bach 2.7', 'bach21'])
        self.assertEqual(generations, sorted(generations), 'the generations in the order of their years')
        ids = set(re.findall(r'\sid="([^"]+)"', self.page))
        for anchor in re.findall(r'href="#([^"]+)"', self.page):
            self.assertIn(anchor, ids, f'a link on the page leads to #{anchor}, which is not there')
        blocks = [json.loads(block) for block in re.findall(r'<script type="application/ld\+json">(.*?)</script>', self.page, re.S)]
        papers = [entry for block in blocks if isinstance(block, list) for entry in block]
        self.assertEqual([paper['@type'] for paper in papers], ['ScholarlyArticle'] * 3)
        self.assertEqual([paper['datePublished'] for paper in papers], ['2019', '2020', '2025'])
        for paper in papers:
            self.assertIn(html.escape(paper['sameAs']), self.page, 'each paper of the structured data is linked in the list')
        for name, address in self.site['links']:
            self.assertIn(f'<a href="{html.escape(address)}">{html.escape(name)}</a>', self.page)
        # Films and recordings are fetched only when someone presses Play: the film alone is 229 MB.
        for tag in re.findall(r'<(?:video|audio)\b[^>]*>', self.page):
            self.assertIn('preload="none"', tag)

    def test_the_pictures_and_the_manifest_are_there_and_small(self):
        from PIL import Image
        with Image.open(Path(self.target, 'social.png')) as picture:
            self.assertEqual(picture.size, (1200, 630), 'the size social networks show')
        self.assertLess(Path(self.target, 'favicon.ico').stat().st_size, 10_000)
        manifest = json.loads(Path(self.target, 'manifest.webmanifest').read_text(encoding='utf-8'))
        for icon in manifest['icons']:
            self.assertTrue(Path(self.target, icon['src']).is_file(), icon['src'])

    def test_the_versioned_folder_and_the_zip_hold_the_page(self):
        versions = list(Path(self.target, 'v').iterdir())
        folders = [path for path in versions if path.is_dir()]
        self.assertEqual(len(folders), 1, 'one versioned folder per build')
        self.assertIn(f'v/{folders[0].name}/', self.page)
        for name in ('kernel.wasm', 'js/main.js', 'js/glyphs.js', 'js/media.js', 'style.css', 'check.json', 'media/bach-2.0-score.svg'):
            self.assertTrue(Path(folders[0], name).is_file(), name)
        self.assertTrue(Path(self.target, '.htaccess').is_file() and Path(self.target, 'v', '.htaccess').is_file())
        with zipfile.ZipFile(Path(self.target).parent / 'bach.zip') as archive:
            names = set(archive.namelist())
        self.assertIn('bach/index.html', names)
        self.assertIn(f'bach/v/{folders[0].name}/kernel.wasm', names)


if __name__ == '__main__':
    unittest.main()

"""Tests of what the single-file program is made of (see gui/program.py and gui/build_exe.py).

    python -m unittest discover -s gui/tests -t .        (from the project folder)

Most of them hold the NumPy engine (gui/engine.py) against PyTorch, so unlike test_gui.py they need
PyTorch and music21. The tests that use a trained model are skipped while there is none. Building the
program itself is not tested here: that takes minutes, and "step 5 - build_exe.bat" checks its own result.
"""
import itertools
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')   # before Qt starts: draw into memory, not on a screen

import numpy as np  # noqa: E402

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT)

from gui import build_exe, engine, program  # noqa: E402
from gui.models import ModelFile, find_models, load_model  # noqa: E402

WORDS = ['RST_0.5', 'RST_0.25', 'C5_0.5', 'C5_0.25', 'D5_0.25', 'E-5_0.25', 'E5_0.5', 'F#5_0.25', 'G5_1', 'A5_0.25',
         'B-4_0.5', 'B4_0.25', 'C4_0.25', 'G3_2', 'D6_0.125', 'A4_0.75', 'RST_4', 'F4_1.5']


class FakeWorker:
    """What export_engine reads from a model.Worker: the network, the vocabulary and the context length."""

    def __init__(self, network, words: list[str]):
        self.model = network
        self.map_direct = {word: index for index, word in enumerate(words)}
        self.map_reverse = dict(enumerate(words))
        self.c = {'number_of_steps': 32}


def random_network(seed: int = 0, hidden: int = 32, heads: int = 4, **options):
    """An untrained network.TorchModule for WORDS with the given options. Every weight is random,
    including the ones that training starts at zero, so that no layer is tested as a no-op."""
    import torch
    from network import TorchModule
    from sequences import note_token_features
    torch.manual_seed(seed)
    music_aware = any(options.get(key) for key in ('structured_embedding', 'pitch_relations', 'pattern_pointers'))
    words = {word: index for index, word in enumerate(WORDS)}
    network = TorchModule(len(WORDS), words, dict(enumerate(WORDS)), hidden, attn_heads=heads,
                          token_features=note_token_features(WORDS) if music_aware else None, **options).cpu().eval()
    with torch.no_grad():
        for name, parameter in network.named_parameters():
            if name.startswith('ptr_') or name.endswith('.B') or 'bias' in name:
                parameter.copy_(torch.randn_like(parameter) * 0.3)
    return network


def exported(network) -> engine.Engine:
    """The engine made from a network, by way of an engine file as in the build."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'note_model' + engine.EXTENSION)
        engine.export_engine(FakeWorker(network, WORDS), path)
        return engine.Engine.load(path)


def windows(rng: random.Random) -> list[list[int]]:
    """Token windows that reach the network's corners: a single token, rests only, a rest before the first
    note, and random tokens of several lengths up to the context."""
    rest, note = WORDS.index('RST_0.5'), WORDS.index('C5_0.5')
    fixed = [[note], [rest], [rest, rest, rest], [rest, note, rest], [note, rest, rest, note]]
    return fixed + [[rng.randrange(len(WORDS)) for _ in range(length)] for length in (2, 5, 13, 31, 32, 32)]


class EngineTest(unittest.TestCase):
    """gui/engine.py computes what network.py computes."""

    def assert_same_scores(self, network, message: str):
        import torch
        candidate = exported(network)
        for ids in windows(random.Random(1)):
            with torch.no_grad():
                expected = network(torch.tensor([ids], dtype=torch.long))[0, -1].numpy()
            difference = float(np.abs(expected - candidate.scores(ids)).max())
            self.assertLess(difference, 1e-4 * max(1.0, float(np.abs(expected).max())), f'{message}, window {ids}')

    def test_scores_match_pytorch_for_every_combination_of_options(self):
        flags = ('structured_embedding', 'pitch_relations', 'pattern_pointers', 'add_causal_attn', 'tie_weights')
        for number, values in enumerate(itertools.product((False, True), repeat=len(flags))):
            options = dict(zip(flags, values))
            self.assert_same_scores(random_network(number, **options), str(options))

    def test_scores_match_pytorch_with_lora_adapters(self):
        for number, targets in enumerate(('ih,hh,out,emb', 'out', 'emb,hh', 'ih')):
            for tied in (False, True):
                network = random_network(number, lora_enable=True, lora_targets=targets, tie_weights=tied,
                                         structured_embedding=True, pitch_relations=True)
                self.assert_same_scores(network, f'LoRA on {targets}, tie_weights={tied}')

    def test_scores_match_pytorch_for_other_sizes(self):
        for hidden, heads in ((16, 1), (24, 2), (48, 8)):
            network = random_network(hidden, hidden=hidden, heads=heads, pitch_relations=True, pattern_pointers=True)
            self.assert_same_scores(network, f'hidden size {hidden}, {heads} heads')

    def test_an_unknown_layer_is_refused(self):
        import torch
        network = random_network()
        network.something_new = torch.nn.Linear(4, 4)
        with self.assertRaisesRegex(ValueError, 'something_new'):
            exported(network)

    def test_the_same_notes_are_drawn_as_with_pytorch(self):
        """Both sides sample with sampling.py from NumPy's generator, so equal scores give equal notes."""
        import torch
        from sampling import pitch_rows, sample, sample_staged
        network = random_network(3, structured_embedding=True, pitch_relations=True, tie_weights=True)
        candidate = exported(network)
        token_pitch, rest_row = pitch_rows(WORDS)
        for rhythm_temperature in (1.0, 0.0):            # in stages, and whole tokens
            candidate.c.update(temperature=0.9, rhythm_temperature=rhythm_temperature)
            prompt = ['C5_0.5', 'D5_0.25', 'RST_0.25', 'G5_1']
            engine.seed(5)
            ours = list(candidate.continuation(prompt, 80))
            engine.seed(5)
            ids = [WORDS.index(word) for word in prompt]
            for _ in range(80):
                with torch.no_grad():
                    logits = network(torch.tensor([ids[-32:]], dtype=torch.long))[:, -1, :]
                if rhythm_temperature > 0:
                    ids.append(sample_staged(logits, token_pitch, rest_row, 0.9, rhythm_temperature)[1])
                else:
                    ids.append(sample(logits, 0.9)[1])
            self.assertEqual(ours, [WORDS[index] for index in ids[len(prompt):]])

    def test_continuation_refuses_unknown_tokens(self):
        candidate = exported(random_network())
        with self.assertRaises(ValueError):
            next(candidate.continuation(['H2_1'], 1))
        with self.assertRaises(ValueError):
            next(candidate.continuation([], 1))

    def test_a_file_of_another_format_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'note_model' + engine.EXTENSION)
            with open(path, 'wb') as file:
                np.savez(file, meta=np.array(json.dumps({'format': engine.FORMAT + 1})), words=np.array(WORDS))
            with self.assertRaisesRegex(ValueError, 'format'):
                engine.Engine.load(path)


class ModelFilesTest(unittest.TestCase):
    """How the GUI finds models when PyTorch files and engine files are about."""

    def folder_with(self, *names: str) -> str:
        root = tempfile.mkdtemp()
        folder = os.path.join(root, 'bach', 'violin')
        os.makedirs(folder)
        for name in names + ('note_vocabulary.json',):
            open(os.path.join(folder, name), 'wb').close()
        return root

    def test_engine_files_are_found_where_there_is_no_pytorch_file(self):
        root = self.folder_with('note_model.npz', 'note_model_plain.npz', 'notes.npz', 'note_model_best.torch')
        found = find_models(root)
        self.assertEqual([(m.variant, os.path.basename(m.path)) for m in found],
                         [('', 'note_model.npz'), ('plain', 'note_model_plain.npz')])

    def test_the_pytorch_file_wins_over_its_engine_file(self):
        root = self.folder_with('note_model.npz', 'note_model.torch', 'note_model_plain.npz')
        found = find_models(root)
        self.assertEqual([os.path.basename(m.path) for m in found], ['note_model.torch', 'note_model_plain.npz'])

    def test_a_model_is_remembered_by_a_key_without_its_folder(self):
        here = ModelFile('bach', 'violin', 'plain', os.path.join('somewhere', 'note_model_plain.torch'))
        there = ModelFile('bach', 'violin', 'plain', os.path.join('elsewhere', 'note_model_plain.npz'))
        self.assertEqual(here.key, there.key)
        self.assertNotEqual(here.key, ModelFile('bach', 'violin', '', 'note_model.torch').key)


class ProgramTest(unittest.TestCase):
    def test_compositions_go_next_to_the_single_file_program(self):
        self.assertEqual(program.default_output_folder('project'), os.path.join('project', 'gui', 'output'))
        frozen, executable = program.FROZEN, sys.executable
        try:
            program.FROZEN, sys.executable = True, os.path.join(tempfile.gettempdir(), 'somewhere', 'bach21.exe')
            self.assertEqual(program.default_output_folder('project'),
                             os.path.join(tempfile.gettempdir(), 'somewhere', program.OUTPUT_FOLDER_NAME))
        finally:
            program.FROZEN, sys.executable = frozen, executable

    def test_closing_the_boot_picture_is_harmless_outside_the_program(self):
        program.close_boot_splash()


class PicturesTest(unittest.TestCase):
    """The icon and the page shown while unpacking, as the build draws them."""

    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        from gui import theme
        from gui.render import MusicFont
        cls.app = QApplication.instance() or QApplication([])
        theme.load_fonts()
        cls.font = MusicFont()

    def test_the_icon_file_holds_every_size(self):
        from gui import theme
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'bach21.ico')
            build_exe.write_icon(theme.app_icon(self.font), path)
            with open(path, 'rb') as file:
                data = file.read()
        reserved, kind, count = struct.unpack_from('<HHH', data, 0)
        self.assertEqual((reserved, kind, count), (0, 1, 7))
        sizes, end = [], 6 + 16 * count
        for index in range(count):
            width, height, _, _, planes, bits, length, offset = struct.unpack_from('<BBBBHHII', data, 6 + 16 * index)
            self.assertEqual((width, planes, bits, offset), (height, 1, 32, end), 'entries follow each other')
            sizes.append(width or 256)
            end += length
            if width:       # a bitmap: its header gives the width, and twice the height (picture and mask)
                self.assertEqual(struct.unpack_from('<Iii', data, offset), (40, width, 2 * width))
            else:           # 256 pixels: a PNG
                self.assertEqual(data[offset:offset + 8], b'\x89PNG\r\n\x1a\n')
        self.assertEqual(sizes, [16, 24, 32, 48, 64, 128, 256])
        self.assertEqual(end, len(data))

    def test_the_style_sheet_finds_its_icons_in_a_folder_with_an_unusual_name(self):
        """The single-file program runs from a temporary folder below the user's own, and user names have
        accented letters and apostrophes. An unquoted path with one of those makes Qt reject the whole
        style sheet."""
        import shutil
        from PySide6.QtWidgets import QCheckBox
        from gui import theme

        def indicator(sheet: str) -> set:
            box = QCheckBox('x')
            box.setChecked(True)
            box.setStyleSheet(sheet)
            box.resize(80, 40)
            image = box.grab().toImage()
            return {image.pixel(x, y) for x in range(0, 30) for y in range(0, 40)}

        with tempfile.TemporaryDirectory() as folder:
            icons = os.path.join(folder, "Ștefan O'Neil", 'icons')
            shutil.copytree(theme.ICON_DIR, icons)
            there = theme.STYLE_SHEET.replace(theme.ICON_DIR, icons.replace(os.sep, '/'))
            nowhere = theme.STYLE_SHEET.replace(theme.ICON_DIR, os.path.join(folder, 'no such folder').replace(os.sep, '/'))
            self.assertIn("Ștefan O'Neil", there)
            usual = indicator(theme.STYLE_SHEET)
            self.assertNotEqual(usual, indicator(nowhere), 'the check mark shows in what is compared')
            self.assertEqual(indicator(there), usual, 'the check box looks the same from the unusual folder')

    def test_the_unpacking_page_has_the_size_of_the_splash_screen(self):
        from gui import splash
        picture = splash.still(self.font, 'Unpacking…')
        self.assertEqual((picture.width(), picture.height()), (splash.WIDTH, splash.HEIGHT))
        colours = {picture.pixel(x, y) for x in range(0, splash.WIDTH, 5) for y in range(0, splash.HEIGHT, 5)}
        self.assertGreater(len(colours), 20, 'something is drawn on the page')
        # PyInstaller shows pure magenta as transparent on Windows, so the page must not contain it.
        self.assertNotIn(0xffff00ff, colours)


@unittest.skipUnless(find_models(), 'needs a trained model in bach21data')
class TrainedModelTest(unittest.TestCase):
    """The build's own check, and the self-test, on the trained models of this project."""

    def test_the_build_writes_engine_files_that_agree_with_pytorch(self):
        with tempfile.TemporaryDirectory() as bundle:
            expectations = build_exe.stage_models(bundle=bundle)     # raises BuildError if they disagree
            staged = find_models(os.path.join(bundle, 'bach21data'))
            self.assertEqual(sorted(expectations['models']), sorted(model.key for model in find_models()))
            self.assertEqual([model.key for model in staged], [model.key for model in find_models()])
            for model in staged:
                self.assertTrue(model.path.endswith(engine.EXTENSION))
                loaded = load_model(model)
                self.assertIsInstance(loaded.worker, engine.Engine)
                self.assertEqual(len(expectations['models'][model.key]['generated']), build_exe.PIECE_LENGTH)
                self.assertTrue(loaded.corpus_phrase(8), 'the training music is next to the engine file')

    def test_the_self_test_passes_in_the_project(self):
        with tempfile.TemporaryDirectory() as folder:
            report = os.path.join(folder, 'report.txt')
            result = subprocess.run([sys.executable, '-m', 'gui.selftest', report], cwd=PROJECT, timeout=300,
                                    capture_output=True, text=True)
            with open(report, 'rt', encoding='utf-8') as file:
                text = file.read()
        self.assertEqual(result.returncode, 0, text + result.stderr)
        self.assertTrue(text.rstrip().endswith('RESULT: OK'), text)


if __name__ == '__main__':
    unittest.main()

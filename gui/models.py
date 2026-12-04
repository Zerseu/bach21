"""The trained models on disk, and composing with them: finding, loading, generating, writing files.

The GUI never trains. It looks for trained note models in bach21data/<composer>/<folder>/, where
<folder> is the instrument the model was trained on (or 'all'), and uses model.Worker to sample.

Loading reads the network's shape from the model file itself (which optional layers it has, its width),
so a model still loads after config.ini changed. Sampling settings (temperatures) come from the GUI.

A model comes in one of two files. In the project it is the PyTorch file that training wrote
(note_model.torch), run by model.Worker. The single-file program built by "step 5 - build_exe.bat" has
no PyTorch; it carries each model as an engine file (note_model.npz) that engine.Engine runs with NumPy
alone, with the same results. Everything after loading treats the two alike.
"""
import csv
import datetime
import json
import os
import random
from dataclasses import dataclass, field
from typing import Callable, Optional

from config import DATA_ROOT, ROOT, seed_everything
from gui import engine
from gui.program import default_output_folder
from gui.vocab import REST, Vocabulary

MODEL_PREFIX = 'note_model'           # note_model.torch, plus variants such as note_model_plain.torch
TORCH_EXTENSION = '.torch'            # a model as training saved it; engine.EXTENSION is the other kind of file
DEFAULT_MODEL = ('bach', 'violin', '')
OUTPUT_DIR = default_output_folder(ROOT)
COMPOSERS = {'bach': 'J. S. Bach', 'mozart': 'W. A. Mozart', 'beethoven': 'L. van Beethoven', 'haydn': 'J. Haydn',
             'handel': 'G. F. Handel', 'vivaldi': 'A. Vivaldi', 'schubert': 'F. Schubert', 'chopin': 'F. Chopin'}


@dataclass(frozen=True)
class ModelFile:
    """A trained model found on disk."""
    composer: str           # folder name, for example 'bach'
    folder: str             # instrument folder, for example 'violin', or 'all'
    variant: str            # '' for note_model.torch, 'plain' for note_model_plain.torch
    path: str

    @property
    def instruments(self) -> list[str]:
        """The instrument list model.Worker expects for this folder."""
        return [] if self.folder == 'all' else [self.folder]

    @property
    def label(self) -> str:
        """Name for the model list, for example 'Bach, violin' or 'Bach, violin (plain)'."""
        where = 'all instruments' if self.folder == 'all' else self.folder
        name = f'{self.composer.capitalize()}, {where}'
        return f'{name} ({self.variant})' if self.variant else name

    @property
    def composer_name(self) -> str:
        return COMPOSERS.get(self.composer.lower(), self.composer.capitalize())

    @property
    def directory(self) -> str:
        return os.path.dirname(self.path)

    @property
    def key(self) -> str:
        """Names the model wherever its file is, for example 'bach/violin/' or 'bach/violin/plain'. The
        GUI remembers the chosen model by it: the path would not do, since the single-file program
        unpacks its models into a different temporary folder at every start."""
        return f'{self.composer}/{self.folder}/{self.variant}'


def find_models(data_root: str = DATA_ROOT) -> list[ModelFile]:
    """Every trained note model under data_root that has its vocabulary next to it, default model first.

    A model is a PyTorch file or an engine file (see the top of this module). Where a folder has both for
    the same model, the PyTorch file is the one listed: it is the original.
    """
    found = []
    if not os.path.isdir(data_root):
        return found
    for composer in sorted(os.listdir(data_root)):
        composer_dir = os.path.join(data_root, composer)
        if not os.path.isdir(composer_dir):
            continue
        for folder in sorted(os.listdir(composer_dir)):
            directory = os.path.join(composer_dir, folder)
            if not os.path.isfile(os.path.join(directory, 'note_vocabulary.json')):
                continue
            files: dict[str, str] = {}      # name without extension -> file name
            for name in sorted(os.listdir(directory)):
                stem, extension = os.path.splitext(name)
                if extension not in (TORCH_EXTENSION, engine.EXTENSION):
                    continue
                if not stem.startswith(MODEL_PREFIX) or stem == 'note_model_best':
                    continue
                if extension == TORCH_EXTENSION or stem not in files:
                    files[stem] = name
            for stem, name in files.items():
                variant = stem[len(MODEL_PREFIX):].lstrip('_')
                found.append(ModelFile(composer, folder, variant, os.path.join(directory, name)))
    found.sort(key=lambda m: ((m.composer, m.folder, m.variant) != DEFAULT_MODEL, m.composer, m.folder, m.variant))
    return found


@dataclass
class LoadedModel:
    """A model ready to compose with."""
    file: ModelFile
    # model.Worker for a PyTorch file (model.py is only imported by load_model: it needs PyTorch and
    # music21), engine.Engine for an engine file. compose() uses what the two have in common: the
    # sampling settings in `c`, and continuation().
    worker: object
    vocabulary: Vocabulary
    weights: int
    held_out_loss: Optional[float]      # best validation loss from note_log.csv, if there is one
    context: int                        # tokens the model looks back (number_of_steps)
    # Seeds the random generators before a composition, so that a variation number gives the same piece
    # every time. The engine has its own, because config.seed_everything also seeds PyTorch.
    reseed: Callable[[int], None] = seed_everything

    def corpus_phrase(self, length: int = 16, rng: Optional[random.Random] = None, flowing: bool = False) -> list[str]:
        """A random phrase of real music from the model's training file (note_input.txt): `length` tokens
        from a random place inside one part, not starting with a rest. Empty if the file is missing.

        flowing=True prefers a phrase of running eighths and 16ths without rests and with few sharps or
        flats, typical of the music and a good first impression; it tries a few hundred places and falls
        back to the last phrase it tried.
        """
        rng = rng or random.Random()
        path = os.path.join(self.file.directory, 'note_input.txt')
        if not os.path.isfile(path):
            return []
        with open(path, 'rt') as file:
            parts = [line.split() for line in file if len(line.split()) > length]
        if not parts:
            return []
        phrase: list[str] = []
        for attempt in range(300 if flowing else 1):
            part = rng.choice(parts)
            start = rng.randrange(0, len(part) - length)
            while start < len(part) - length and part[start].startswith(REST):   # do not open with a rest
                start += 1
            phrase = [token for token in part[start:start + length] if token in self.vocabulary]
            running = sum(token.endswith(('_0.25', '_0.5')) and not token.startswith(REST) for token in phrase)
            altered = sum(('#' in token or '-' in token.split('_')[0]) for token in phrase)
            if not flowing or (running == len(phrase) == length and altered <= 3):
                break
        return phrase


def load_model(file: ModelFile) -> LoadedModel:
    """Loads a model for composing. Call it off the GUI thread: reading the weights takes a moment, and
    where model.py is not loaded yet (the GUI loads it during its start) the first call imports music21."""
    if file.path.endswith(engine.EXTENSION):
        # An engine file holds everything about the model, the vocabulary included.
        network = engine.Engine.load(file.path)
        return LoadedModel(file, network, Vocabulary(network.words), network.weights, _best_loss(file.directory),
                           network.c['number_of_steps'], reseed=engine.seed)
    import torch
    from model import Worker

    state = torch.load(file.path, map_location='cpu')
    worker = Worker(file.composer, file.instruments)
    c = worker.c
    # The shape of the network, read from the saved weights rather than trusted from config.ini.
    c['hidden_size'] = int(state['embedding.weight'].shape[1])
    c['structured_embedding'] = 'emb_pitch.weight' in state
    c['pitch_relations'] = 'emb_interval.weight' in state
    c['pattern_pointers'] = 'ptr_pitch.weight' in state
    c['add_causal_attn'] = any(key.startswith('post_attn.') for key in state)
    c['tie_weights'] = 'linear.weight' in state and torch.equal(state['linear.weight'], state['embedding.weight'])
    c['lora_enable'] = any('parametrizations' in key for key in state)
    worker.load(file.path)
    weights = sum(p.numel() for p in worker.model.parameters())

    with open(os.path.join(file.directory, 'note_vocabulary.json'), 'rt') as handle:
        vocabulary = Vocabulary(json.load(handle))
    return LoadedModel(file, worker, vocabulary, weights, _best_loss(file.directory), c['number_of_steps'])


def _best_loss(directory: str) -> Optional[float]:
    """Lowest validation loss in note_log.csv, or None."""
    path = os.path.join(directory, 'note_log.csv')
    try:
        with open(path, 'rt', newline='') as file:
            losses = [float(row['validation_loss']) for row in csv.DictReader(file) if row.get('validation_loss')]
    except (OSError, ValueError, KeyError):
        return None
    return min(losses) if losses else None


@dataclass
class Settings:
    """Everything that decides a composition, besides the model and the seed phrase."""
    length: int = 1000                  # new notes (and rests) to write
    variation: int = 1                  # random seed: the same settings and variation give the same piece
    temperature: float = 0.8            # pitch temperature
    rhythm_temperature: float = 1.0     # rest/duration temperature
    tempo: int = 96                     # quarter notes per minute, for the files and for playback
    include_seed: bool = True           # write the seed phrase into the files too


@dataclass
class Composition:
    """A finished (or stopped) composition and the files written for it."""
    model: ModelFile
    seed: list[str]
    generated: list[str]
    settings: Settings
    stopped: bool = False
    files: dict[str, str] = field(default_factory=dict)   # 'midi', 'musicxml', 'json' -> path

    @property
    def tokens(self) -> list[str]:
        """What the score shows: the seed phrase, then the new notes."""
        return self.seed + self.generated


def compose(loaded: LoadedModel, seed: list[str], settings: Settings,
            on_token: Callable[[str], None], should_stop: Callable[[], bool]) -> Composition:
    """Continues the seed phrase with settings.length new tokens, reporting each one through on_token.

    Sampling is seeded with settings.variation, so the result is reproducible. should_stop is polled
    after every token; stopping early keeps what was written so far.
    """
    worker = loaded.worker
    worker.c['temperature'] = settings.temperature
    worker.c['rhythm_temperature'] = settings.rhythm_temperature
    worker.c['top_p'] = 1.0
    worker.c['motif_threshold'] = 0.0
    loaded.reseed(settings.variation)
    generated = []
    stopped = False
    for token in worker.continuation(seed, settings.length):
        generated.append(token)
        on_token(token)
        if should_stop():
            stopped = True
            break
    return Composition(loaded.file, list(seed), generated, settings, stopped)


def write_files(composition: Composition, folder: str = OUTPUT_DIR) -> dict[str, str]:
    """Writes the composition as MIDI, MusicXML and a JSON record of how it was made; returns the paths.

    File names hold the model, the variation and the time, for example
    bach-violin_variation7_20261129-151502.mid.
    """
    from data import split_note_token, write_score

    os.makedirs(folder, exist_ok=True)
    model = composition.model
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    variant = f'-{model.variant}' if model.variant else ''
    name = f'{model.composer}-{model.folder}{variant}_variation{composition.settings.variation}_{stamp}'
    stem = os.path.join(folder, name)
    tokens = composition.tokens if composition.settings.include_seed else composition.generated
    pitches, durations = zip(*[split_note_token(token) for token in tokens]) if tokens else ((), ())
    paths = {'midi': stem + '.mid', 'musicxml': stem + '.musicxml', 'json': stem + '.json'}
    write_score(list(pitches), list(durations), paths['midi'], paths['musicxml'],
                quarter_notes_per_minute=composition.settings.tempo)
    record = {
        'model': os.path.relpath(model.path, ROOT),
        'settings': composition.settings.__dict__,
        'seed': composition.seed,
        'generated': composition.generated,
        'stopped_early': composition.stopped,
    }
    with open(paths['json'], 'wt') as file:
        json.dump(record, file, indent=1)
    composition.files = paths
    return paths


def read_seed_file(path: str) -> list[str]:
    """Seed tokens from a file: a JSON record written by write_files (its seed phrase) or a text file of
    tokens separated by spaces, such as note_output.txt.

    Raises OSError or ValueError (which covers broken JSON and files that are not text) when the file
    cannot be read as either. Whether the tokens are notes the model knows is for the caller to check.
    """
    with open(path, 'rt', encoding='utf-8') as file:
        text = file.read()
    if path.lower().endswith('.json'):
        record = json.loads(text)
        seed = record.get('seed') if isinstance(record, dict) else None
        if not isinstance(seed, list):
            raise ValueError('This JSON file is not the record of a bach21 composition: it has no seed phrase.')
        return [str(token) for token in seed]
    return text.split()

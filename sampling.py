"""Drawing the next token from the scores (logits) the network gives to every token.

Nothing here needs PyTorch: the scores arrive as numbers and the random draws come from NumPy's global
generator (seed it with config.seed_everything for a reproducible piece). model.Worker uses these
functions when it samples, and so does the NumPy engine of the GUI's single-file program (gui/engine.py),
which has no PyTorch at all. Because both draw with the same code from the same generator, they write the
same piece for the same seed whenever their scores agree.
"""
import numpy as np

from data import REST_TOKEN, split_note_token


def _as_array(logits) -> np.ndarray:
    """The scores of shape (1, vocabulary) as a float64 array of shape (vocabulary,).

    Accepts a NumPy array or a PyTorch tensor (recognised by its detach method, so that this module does
    not have to import PyTorch).
    """
    if hasattr(logits, 'detach'):
        logits = logits.detach().numpy()
    return np.asarray(logits, dtype=np.float64)[0]


def pitch_rows(words: list[str]) -> tuple[np.ndarray, int]:
    """For note tokens, given in id order: an array with, for every token id, the row of its pitch among
    the distinct pitches of the vocabulary (the rest counts as a pitch), and the row of the rest (-1 if the
    vocabulary has no rest token). The staged sampling needs both.

    The pitches are numbered in the alphabetical order of their names. The order matters: the pitch is
    drawn by its row, so a different order would turn the same random number into a different note.
    """
    names = [split_note_token(word)[0] for word in words]
    rows = {name: row for row, name in enumerate(sorted(set(names)))}
    return np.array([rows[name] for name in names]), rows.get(REST_TOKEN, -1)


def sample(logits, temperature: float = 1.0, top_p: float = 1.0) -> tuple[float, int]:
    """Temperature sampling from logits of shape (1, vocabulary), optionally restricted to the smallest set
    of tokens whose probabilities add up to top_p (nucleus sampling). Returns (top probability, token id)."""
    # Softmax in float64 (subtracting the maximum keeps exp from overflowing); temperatures below 1 make
    # the distribution sharper, above 1 flatter. prob_max is measured after the temperature is applied.
    pred = _as_array(logits) / temperature
    pred = np.exp(pred - np.max(pred))
    pred = pred / np.sum(pred)
    prob_max = float(np.max(pred))
    if top_p < 1.0:
        order = np.argsort(-pred)
        keep = order[:int(np.searchsorted(np.cumsum(pred[order]), top_p)) + 1]
        nucleus = np.zeros_like(pred)
        nucleus[keep] = pred[keep]
        pred = nucleus / np.sum(nucleus)
    return prob_max, int(np.random.choice(len(pred), p=pred))


def _sharpen(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    """Applies a temperature to probabilities: p ** (1 / temperature), renormalised. Below 1 the likely
    choices become likelier, above 1 the distribution flattens; zero entries stay zero."""
    # Dividing by the largest entry first keeps it at exactly 1, so a low temperature cannot round
    # every entry down to zero.
    powered = np.power(probabilities / np.max(probabilities), 1.0 / temperature)
    return powered / np.sum(powered)


def sample_staged(logits, token_pitch: np.ndarray, rest_row: int, temperature: float = 1.0,
                  rhythm_temperature: float = 1.0, top_p: float = 1.0) -> tuple[float, int]:
    """Samples a note token in three stages, so that melody and rhythm can have different temperatures.

    One temperature for whole tokens cannot serve both: low enough to keep the melody in key, it makes
    the rhythm monotonous and lets pieces lock into a loop. The stages regroup the model's own
    probabilities P(token) by the chain rule:

    1. Rest or note? P(rest) is the summed probability of the rest tokens. A rhythmic decision, so it
       uses rhythm_temperature.
    2. For a note, which pitch? P(pitch) is the summed probability of all tokens with that pitch. It
       uses `temperature`, and optionally only the top_p nucleus of pitches.
    3. How long? P(token) among the tokens of the chosen pitch (or the rest tokens), at
       rhythm_temperature.

    logits: (1, vocabulary). token_pitch and rest_row: see pitch_rows.
    Returns (top probability, token id). The top probability is that of the most likely whole token at
    `temperature`, as sample() returns it, so motif_threshold means the same with both.
    """
    scaled = _as_array(logits)
    token_probability = np.exp(scaled - np.max(scaled))
    token_probability = token_probability / np.sum(token_probability)             # P(token) at temperature 1
    prob_max = float(np.max(_sharpen(token_probability, temperature)))
    pitch_probability = np.bincount(token_pitch, weights=token_probability)       # P(pitch), rest included

    # Stage 1: rest or note.
    is_rest = False
    if rest_row >= 0:
        rest = min(max(float(pitch_probability[rest_row]), 0.0), 1.0)
        rest_or_note = _sharpen(np.array([rest, 1.0 - rest]), rhythm_temperature)
        is_rest = bool(np.random.random() < rest_or_note[0])

    # Stage 2: the pitch.
    if is_rest:
        row = rest_row
    else:
        notes = pitch_probability.copy()
        if rest_row >= 0:
            notes[rest_row] = 0.0
        notes = _sharpen(notes / np.sum(notes), temperature)
        if top_p < 1.0:
            order = np.argsort(-notes)
            keep = order[:int(np.searchsorted(np.cumsum(notes[order]), top_p)) + 1]
            nucleus = np.zeros_like(notes)
            nucleus[keep] = notes[keep]
            notes = nucleus / np.sum(nucleus)
        row = int(np.random.choice(len(notes), p=notes))

    # Stage 3: the duration, among the tokens that have the chosen pitch.
    candidates = np.flatnonzero(token_pitch == row)
    durations = _sharpen(token_probability[candidates] / np.sum(token_probability[candidates]), rhythm_temperature)
    return prob_max, int(candidates[np.random.choice(len(candidates), p=durations)])

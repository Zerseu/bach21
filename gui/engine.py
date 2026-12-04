"""The trained network once more, in NumPy: what the single-file program composes with.

PyTorch is by far the largest thing the GUI needs (a program that bundles it is about four times as big),
and the GUI only ever uses it to run one small trained network forwards. So the single-file program that
"step 5 - build_exe.bat" builds carries no PyTorch. Instead:

- the build writes every trained model once more as an *engine file* (export_engine: a .npz file with
  the weights as plain arrays, the vocabulary, and the few settings the network's shape depends on);
- the program loads that file and computes the network's scores with the Engine below.

The engine follows network.TorchModule.forward step for step, in the same 32-bit arithmetic, and draws
the notes with the same code as PyTorch's side (sampling.py) from the same random generator. Its scores
agree with PyTorch's to about five decimal places, which is as closely as PyTorch agrees with itself on
another processor, so in practice it writes the same piece for the same seed phrase and variation. That
is not taken on trust: the build compares the two on every model before it bundles anything
(build_exe.check_engine), and gui/tests compares them as well.

What it leaves out is everything the GUI does not use: training, dropout (off when composing), batches
(it scores one window at a time, and only the position after the last token), and the continuation of
corpus motifs (motif_threshold, which the GUI keeps at 0).

When network.py changes, this file has to follow. A change the engine does not know about cannot slip
through unnoticed: export_engine refuses layers it has not heard of, and the comparison of the scores
fails the build when the arithmetic differs.

Nothing here imports PyTorch. export_engine is handed a loaded model.Worker and only calls methods of
the objects it is given.
"""
import json
import random
import sys
from typing import Iterator, Optional, Sequence

import numpy as np

FORMAT = 1                      # of engine files; a program refuses a file of another format
EXTENSION = '.npz'              # note_model.torch becomes note_model.npz

# The parameters of network.TorchModule that export_engine knows how to carry over, as prefixes of their
# names in the model's state. Anything else is a layer this engine has never heard of.
KNOWN_PARAMETERS = ('embedding.', 'lstm.', 'linear.', 'post_attn.mha.', 'post_attn.ln.', 'emb_pitch.',
                    'emb_duration.', 'emb_pitch_class.', 'emb_interval.', 'rel_out.', 'ptr_pitch.',
                    'ptr_interval.', 'ptr_duration.', 'emb_post.')


def seed(variation: int):
    """Seeds the generators the sampling draws from, so that a variation number always gives the same
    piece. It is what config.seed_everything does, without the PyTorch generator, which sampling never
    uses."""
    random.seed(variation)
    np.random.seed(variation)


# ----- writing an engine file (while building; PyTorch is there, but only behind the objects passed in)

def _array(tensor) -> np.ndarray:
    """A PyTorch tensor as a NumPy array of its own (float32 for weights, int64 for look-up tables)."""
    return np.array(tensor.detach().cpu().numpy())


def export_engine(worker, path: str) -> dict:
    """Writes the model that `worker` (a model.Worker with its model loaded) holds as an engine file.

    The weights are taken from the live network, not from the model file: that way they are the weights
    the network really computes with (a LoRA adapter is already added to the weight it adapts, tied
    weights are the same matrix) and the look-up tables are the ones PyTorch built from the vocabulary.

    Returns the settings stored with the arrays (the file's 'meta'). Raises ValueError for a network the
    engine cannot reproduce.
    """
    net = worker.model
    network = sys.modules[type(net).__module__]          # network.py, for its constants
    unknown = sorted(name for name in net.state_dict()
                     if not name.startswith(KNOWN_PARAMETERS) and '.parametrizations.' not in name)
    if unknown:
        raise ValueError(f'The network has layers that gui/engine.py does not know: {", ".join(unknown)}. '
                         'The engine has to be brought up to date with network.py.')
    lstm = net.lstm
    if lstm.num_layers != 1 or lstm.bidirectional or getattr(lstm, 'proj_size', 0):
        raise ValueError('gui/engine.py only knows a single one-directional LSTM layer.')

    arrays: dict[str, np.ndarray] = {}
    # The token vectors at the input, exactly as forward() looks them up: the embedding matrix plus,
    # with the music-aware options, the parts a token shares with others of its pitch and duration.
    shared = net._shared_token_parts()
    input_table = net.embedding.weight if shared is None else net.embedding.weight + shared
    arrays['input_table'] = _array(input_table)
    # The matrix of the output layer, exactly as forward() uses it. With tied weights and no adapter on
    # the output layer it is the input table itself, and storing it once saves a quarter of the file.
    if shared is None or not net.tie_weights:
        output_table = net.linear.weight
    else:
        output_table = net.linear.weight + shared
    if not np.array_equal(_array(output_table), arrays['input_table']):
        arrays['output_table'] = _array(output_table)
    arrays['output_bias'] = _array(net.linear.bias)
    if net.emb_post is not None:
        arrays['emb_post'] = _array(net.emb_post.weight)
    # Reading a weight through the layer gives the adapted weight where LoRA wraps it.
    arrays['lstm_ih'] = _array(lstm.weight_ih_l0)
    arrays['lstm_hh'] = _array(lstm.weight_hh_l0)
    arrays['lstm_bias_ih'] = _array(lstm.bias_ih_l0)
    arrays['lstm_bias_hh'] = _array(lstm.bias_hh_l0)

    meta = {
        'format': FORMAT,
        'hidden_size': int(net.hidden_size),
        'number_of_steps': int(worker.c['number_of_steps']),     # the context: tokens the model looks back
        'weights': int(sum(parameter.numel() for parameter in net.parameters())),
        'attention_heads': 0,
        'pitch_relations': bool(net.pitch_relations),
        'pattern_pointers': bool(net.pattern_pointers),
    }
    if net.post_attn is not None:
        attention = net.post_attn.mha
        if not attention._qkv_same_embed_dim or attention.bias_k is not None or attention.add_zero_attn:
            raise ValueError('gui/engine.py only knows plain self-attention (one width, no extra keys).')
        arrays['attention_in'] = _array(attention.in_proj_weight)
        arrays['attention_in_bias'] = _array(attention.in_proj_bias)
        arrays['attention_out'] = _array(attention.out_proj.weight)
        arrays['attention_out_bias'] = _array(attention.out_proj.bias)
        arrays['norm_weight'] = _array(net.post_attn.ln.weight)
        arrays['norm_bias'] = _array(net.post_attn.ln.bias)
        meta['attention_heads'] = int(attention.num_heads)
        meta['norm_eps'] = float(net.post_attn.ln.eps)
    if net.pitch_relations or net.pattern_pointers:
        # What the network knows about the tokens, as PyTorch derived it from the vocabulary.
        arrays['token_midi'] = _array(net.token_midi)            # MIDI pitch per token, -1 for a rest
        arrays['token_pitch'] = _array(net.token_pitch)          # row of the token's pitch
        arrays['token_duration'] = _array(net.token_duration)    # row of the token's duration
        arrays['pitch_midi'] = _array(net.pitch_midi)            # MIDI pitch per pitch row
    if net.pitch_relations:
        arrays['interval_table'] = _array(net.emb_interval.weight)
        arrays['relative'] = _array(net.rel_out.weight)
        arrays['relative_bias'] = _array(net.rel_out.bias)
        meta['max_interval'] = int(network.MAX_INTERVAL)
    if net.pattern_pointers:
        for name in ('ptr_pitch', 'ptr_interval', 'ptr_duration'):
            arrays[name] = _array(getattr(net, name).weight)
            arrays[name + '_bias'] = _array(getattr(net, name).bias)
        meta['pointer_span'] = int(network.POINTER_SPAN)
    arrays['words'] = np.array([worker.map_reverse[index] for index in range(len(worker.map_reverse))])
    arrays['meta'] = np.array(json.dumps(meta))
    with open(path, 'wb') as file:      # an open file, so that NumPy does not add an extension of its own
        np.savez(file, **arrays)
    return meta


# ----- composing with an engine file (in the program; NumPy only)

def _sigmoid(values: np.ndarray, out: np.ndarray) -> np.ndarray:
    """1 / (1 + exp(-values)), written into `out` (which may be `values` itself)."""
    np.negative(values, out=out)
    np.exp(out, out=out)
    out += 1.0
    return np.reciprocal(out, out=out)


class Engine:
    """A trained note model read from an engine file. It offers what the GUI uses of model.Worker:
    the sampling settings in `c`, and continuation().

    Shapes below: H is the hidden size, V the vocabulary size, T the length of the window being scored.
    """

    def __init__(self, arrays: dict[str, np.ndarray]):
        meta = json.loads(str(arrays['meta']))
        if meta.get('format') != FORMAT:
            raise ValueError(f"This model file has format {meta.get('format')}, the program reads format {FORMAT}.")
        self.meta = meta
        self.words: list[str] = [str(word) for word in arrays['words']]
        self.map_direct: dict[str, int] = {word: index for index, word in enumerate(self.words)}
        self.weights: int = meta['weights']
        self.hidden = meta['hidden_size']
        # The sampling settings, under the names model.Worker reads them from config.ini. The GUI sets
        # the temperatures before every composition.
        self.c = {'number_of_steps': meta['number_of_steps'], 'temperature': 0.8, 'rhythm_temperature': 1.0,
                  'top_p': 1.0, 'motif_threshold': 0.0}
        self._rows: Optional[tuple[np.ndarray, int]] = None      # see sampling.pitch_rows; built on first use

        f32 = np.float32
        hidden = self.hidden
        # The LSTM's input weights are applied to all token vectors once, here, instead of to the tokens
        # of every window: row t of the LSTM's input is then a table look-up. (X + Y) @ W = X @ W + Y @ W,
        # so the token part and the interval part can be prepared separately and added per token. The
        # tables are computed in 64-bit, which keeps this rearrangement from adding rounding of its own.
        to_gates = arrays['lstm_ih'].astype(np.float64).T                        # (H, 4H)
        if 'emb_post' in arrays:                                                 # LoRA's projection after the embedding
            to_gates = arrays['emb_post'].astype(np.float64).T @ to_gates
        bias = arrays['lstm_bias_ih'].astype(np.float64) + arrays['lstm_bias_hh'].astype(np.float64)
        self.token_gates = (arrays['input_table'].astype(np.float64) @ to_gates + bias).astype(f32)   # (V, 4H)
        self.recurrent = np.ascontiguousarray(arrays['lstm_hh'], dtype=f32)      # (4H, H)
        self.output_table = np.ascontiguousarray(arrays.get('output_table', arrays['input_table']), dtype=f32)
        self.output_bias = arrays['output_bias'].astype(f32)

        self.heads = meta['attention_heads']
        if self.heads:
            weight, bias = arrays['attention_in'], arrays['attention_in_bias']
            # PyTorch stacks the query, key and value projections in one matrix, in that order.
            self.query, self.query_bias = weight[:hidden].astype(f32), bias[:hidden].astype(f32)
            self.key_value = np.ascontiguousarray(weight[hidden:].T, dtype=f32)   # (H, 2H): keys, then values
            self.key_value_bias = bias[hidden:].astype(f32)
            self.attention_out = arrays['attention_out'].astype(f32)
            self.attention_out_bias = arrays['attention_out_bias'].astype(f32)
            self.norm_weight, self.norm_bias = arrays['norm_weight'].astype(f32), arrays['norm_bias'].astype(f32)
            self.norm_eps = f32(meta['norm_eps'])

        self.relations = meta['pitch_relations']
        self.pointers = meta['pattern_pointers']
        if self.relations or self.pointers:
            self.token_midi = arrays['token_midi'].astype(np.int64)
            self.token_pitch = arrays['token_pitch'].astype(np.int64)
            self.token_duration = arrays['token_duration'].astype(np.int64)
            self.pitch_midi = arrays['pitch_midi'].astype(np.int64)
            self.pitch_count = len(self.pitch_midi)
            self.duration_count = int(self.token_duration.max()) + 1
        if self.relations:
            self.max_interval = meta['max_interval']
            self.interval_gates = (arrays['interval_table'].astype(np.float64) @ to_gates).astype(f32)   # (2M + 2, 4H)
            self.relative = arrays['relative'].astype(f32)
            self.relative_bias = arrays['relative_bias'].astype(f32)
            self.is_note_row = self.pitch_midi >= 0              # every pitch row except the rest's
        if self.pointers:
            self.span = meta['pointer_span']
            self.pointer = {name: (arrays[name].astype(f32), arrays[name + '_bias'].astype(f32))
                            for name in ('ptr_pitch', 'ptr_interval', 'ptr_duration')}
            # MIDI number -> pitch row, -1 for pitches the vocabulary does not have.
            self.midi_row = np.full(128, -1, dtype=np.int64)
            for row, number in enumerate(self.pitch_midi.tolist()):
                if number >= 0:
                    self.midi_row[number] = row

    @classmethod
    def load(cls, path: str) -> 'Engine':
        """Reads an engine file written by export_engine."""
        with np.load(path, allow_pickle=False) as file:
            return cls({name: file[name] for name in file.files})

    # ----- the network

    def _last_notes(self, midi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For the MIDI pitches of a window (-1 for rests): the pitch of the last note at or before each
        position, and whether there is one (False while the window has only had rests)."""
        positions = np.where(midi >= 0, np.arange(len(midi)), -1)
        last_position = np.maximum.accumulate(positions)         # index of the most recent note
        has_last = last_position >= 0
        return midi[np.maximum(last_position, 0)], has_last

    def scores(self, ids: Sequence[int]) -> np.ndarray:
        """The network's scores (logits) for the token that follows the window `ids`: shape (V,), float32.

        The same computation as network.TorchModule.forward for a batch of one window, of which only the
        last position is worked out to the end: the LSTM has to run over the whole window (it starts from
        a zero state at the window's first token, as in training), but the attention, the output layer
        and the music-aware scores are only needed where the next token is predicted.
        """
        ids = np.asarray(ids, dtype=np.int64)
        length = len(ids)
        hidden = self.hidden

        # The LSTM's input for every position: the prepared row of the token, plus, with pitch_relations,
        # the row of the interval from the note before it.
        gates_in = self.token_gates[ids]                                         # (T, 4H)
        last = has_last = None
        if self.relations or self.pointers:
            midi = self.token_midi[ids]
        if self.relations:
            last, has_last = self._last_notes(midi)
            # The last note strictly before position t is the last note at or before t - 1.
            previous = np.concatenate(([0], last[:-1]))
            has_previous = np.concatenate(([False], has_last[:-1]))
            maximum = self.max_interval
            interval = np.clip(midi - previous, -maximum, maximum) + maximum + 1
            interval = np.where((midi >= 0) & has_previous, interval, 0)         # row 0: no interval
            gates_in = gates_in + self.interval_gates[interval]

        # The LSTM, one token at a time. PyTorch's order of the four gate blocks: input, forget, cell
        # candidate, output. All buffers are made once and written in place; `gate`, `candidate` and so on
        # are views into them, so the loop body is a dozen NumPy calls and no allocation.
        states = np.empty((length, hidden), dtype=np.float32)                    # the output state per position
        cell = np.zeros(hidden, dtype=np.float32)
        state = np.zeros(hidden, dtype=np.float32)
        total = np.empty(4 * hidden, dtype=np.float32)
        scratch = np.empty(hidden, dtype=np.float32)
        input_gate, forget_gate = total[:hidden], total[hidden:2 * hidden]
        candidate, output_gate = total[2 * hidden:3 * hidden], total[3 * hidden:]
        squashed = total[:2 * hidden]                                            # input and forget gate together
        recurrent = self.recurrent
        # A gate that is shut hard makes exp() overflow to infinity on the way to its value of 0. The result
        # is right; only NumPy's warning about it is switched off.
        with np.errstate(over='ignore'):
            for position in range(length):
                np.dot(recurrent, state, out=total)
                total += gates_in[position]
                _sigmoid(squashed, squashed)
                np.tanh(candidate, out=candidate)
                _sigmoid(output_gate, output_gate)
                cell *= forget_gate
                np.multiply(input_gate, candidate, out=scratch)
                cell += scratch
                np.tanh(cell, out=scratch)
                state = states[position]                                         # written straight into its row
                np.multiply(output_gate, scratch, out=state)
        final = states[-1]

        if self.heads:
            # Causal self-attention for the last position, which may look at the whole window. Per head:
            # weights = softmax(query . keys / sqrt(head width)), result = weights . values.
            width = hidden // self.heads
            query = (self.query @ final + self.query_bias).reshape(self.heads, width) * np.float32(width ** -0.5)
            key_value = states @ self.key_value + self.key_value_bias             # (T, 2H)
            keys = key_value[:, :hidden].reshape(length, self.heads, width)
            values = key_value[:, hidden:].reshape(length, self.heads, width)
            weights = np.einsum('hw,thw->ht', query, keys)                       # (heads, T)
            weights = np.exp(weights - weights.max(axis=1, keepdims=True))
            weights /= weights.sum(axis=1, keepdims=True)
            attended = np.einsum('ht,thw->hw', weights, values).reshape(hidden)
            attended = self.attention_out @ attended + self.attention_out_bias
            # Residual connection and LayerNorm (the variance over the H values, not H - 1).
            final = final + attended
            final = final - final.mean()
            final = final / np.sqrt(np.mean(final * final) + self.norm_eps) * self.norm_weight + self.norm_bias

        logits = self.output_table @ final + self.output_bias                    # (V,)

        # The music-aware scores are collected per pitch and per duration and handed to the tokens at the end.
        per_pitch = per_duration = None
        if self.relations:
            # One score per interval from the last note; pitch row p gets the score of the interval that
            # leads from the last note to it. No last note (only rests so far): no scores.
            if has_last[-1]:
                relative = self.relative @ final + self.relative_bias
                index = np.clip(self.pitch_midi - last[-1] + self.max_interval, 0, 2 * self.max_interval)
                per_pitch = relative[index] * self.is_note_row
        if self.pointers:
            pointer_pitch, per_duration = self._pointer_scores(ids, midi, final)
            per_pitch = pointer_pitch if per_pitch is None else per_pitch + pointer_pitch
        if per_pitch is not None:
            logits = logits + per_pitch[self.token_pitch]
        if per_duration is not None:
            logits = logits + per_duration[self.token_duration]
        return logits

    def _pointer_scores(self, ids: np.ndarray, midi: np.ndarray, final: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The pattern_pointers scores for the last position: (per pitch row, per duration row). See
        network.TorchModule._pointer_scores, which this follows for one position."""
        span = self.span
        per_pitch = np.zeros(self.pitch_count, dtype=np.float32)
        per_duration = np.zeros(self.duration_count, dtype=np.float32)
        again_pitch = self.pointer['ptr_pitch'][0] @ final + self.pointer['ptr_pitch'][1]
        again_interval = self.pointer['ptr_interval'][0] @ final + self.pointer['ptr_interval'][1]
        again_duration = self.pointer['ptr_duration'][0] @ final + self.pointer['ptr_duration'][1]
        # recent[k] is the pitch of the note k notes back; recent[0] is the last note itself.
        recent = midi[midi >= 0][::-1][:span + 1].tolist()
        for back in range(1, min(span, len(recent) - 1) + 1):
            # "The pitch from `back` notes ago again."
            per_pitch[self.midi_row[recent[back]]] += again_pitch[back - 1]
            # "The interval from `back` notes ago again": it led from note `back` to note `back - 1`, so
            # from the last note it points at this pitch, which the vocabulary may not have.
            target = recent[0] + recent[back - 1] - recent[back]
            if 0 <= target <= 127 and self.midi_row[target] >= 0:
                per_pitch[self.midi_row[target]] += again_interval[back - 1]
        # "The duration from `back` tokens ago again" (rests count as tokens here).
        for back in range(1, min(span, len(ids)) + 1):
            per_duration[self.token_duration[ids[-back]]] += again_duration[back - 1]
        return per_pitch, per_duration

    # ----- composing

    def pitch_rows(self) -> tuple[np.ndarray, int]:
        """What the staged sampling needs to know about the vocabulary; see sampling.pitch_rows."""
        if self._rows is None:
            from sampling import pitch_rows      # here, not at the top: it brings in music21 (through data.py)
            self._rows = pitch_rows(self.words)
        return self._rows

    def next_token(self, window: Sequence[int]) -> int:
        """Draws the id of the token that follows `window`, as model.Worker.draw does: in stages when
        rhythm_temperature is above 0, otherwise whole tokens with one temperature."""
        from sampling import sample, sample_staged
        logits = self.scores(window)[None, :]
        c = self.c
        if c['rhythm_temperature'] > 0:
            token_pitch, rest_row = self.pitch_rows()
            return sample_staged(logits, token_pitch, rest_row, c['temperature'], c['rhythm_temperature'], c['top_p'])[1]
        return sample(logits, c['temperature'], c['top_p'])[1]

    def continuation(self, prompt: list[str], length: int) -> Iterator[str]:
        """Yields `length` new tokens that continue `prompt`, one at a time: model.Worker.continuation
        without the motifs.

        prompt is a non-empty list of tokens of this model's vocabulary; the model sees at most its last
        number_of_steps tokens. Sampling uses the settings in self.c and the global random state, so call
        seed() first for a reproducible result. The caller may stop early.
        """
        unknown = [word for word in prompt if word not in self.map_direct]
        if not prompt or unknown:
            raise ValueError(f'The prompt must be a non-empty list of known tokens; unknown: {unknown[:5]}')
        number_of_steps = self.c['number_of_steps']
        sentence_ids = [self.map_direct[word] for word in prompt]
        for _ in range(length):
            # A sliding context of the last number_of_steps tokens, the window length used in training.
            token = self.next_token(sentence_ids[-number_of_steps:])
            sentence_ids.append(token)
            yield self.words[token]

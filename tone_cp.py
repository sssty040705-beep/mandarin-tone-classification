"""Mandarin Tone 1–Tone 2 categorization: reconstructed research pipeline.

Train three matched classifiers, generate or reuse PSOLA stimuli, and compute
all identification, cue-conflict and representation measures in the manuscript.
See README_tone_cp.md for reconstruction decisions and usage.
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path

import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy.optimize import least_squares
from scipy.special import expit
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SR, HOP, N_FFT, N_MFCC = 16000, 160, 512, 13
FRAMES = SR // HOP + 1
FLOOR, CEILING = 75, 500
GAIN, SEED, BATCH = 3.5, 42, 32
STEPS = np.arange(1, 11)
ALPHA = (STEPS - 1) / 9
MODELS = {'f0': 1, 'mfcc': 39, 'mfcc_f0_bal': 42}
LABELS = {'f0': 'F0-only', 'mfcc': 'MFCC-only', 'mfcc_f0_bal': 'MFCC+F0 (bal)'}
COLORS = dict(zip(MODELS, ['#0072B2', '#D55E00', '#CC79A7']))
# Each condition specifies (envelope tone, F0 tone), using labels 0 and 1.
CONDITIONS = {'cong_T1': (0, 0), 'cong_T2': (1, 1),
              'T1env_T2f0': (0, 1), 'T2env_T1f0': (1, 0)}


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def save_csv(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def audio_files(folder):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    return sorted(p for p in folder.iterdir() if p.is_file()
                  and p.suffix.lower() in {'.wav', '.mp3'})


def token_id(path):
    # Tone Perfect filenames, e.g. bai1_FV2_MP3.mp3.
    m = re.match(r'^([a-zA-Z]+)([12])_([a-zA-Z]+\d+)(?:_|$)', path.stem)
    if not m:
        raise ValueError(f'Unrecognized Tone Perfect filename: {path.name}')
    return m[1].lower(), int(m[2]) - 1, m[3].upper()


def indexed_tokens(tone1, tone2):
    indices = []
    for label, folder in enumerate((tone1, tone2)):
        index = {}
        for p in audio_files(folder):
            syllable, tone, speaker = token_id(p)
            if tone != label or (syllable, speaker) in index:
                raise ValueError(f'Wrong tone or duplicate token: {p}')
            index[syllable, speaker] = p.resolve()
        indices.append(index)
    return indices


def split_tokens(indices):
    # Group by syllable, not by individual recording. Reuse this split for all models.
    shared = sorted({s for s, _ in indices[0]} & {s for s, _ in indices[1]})
    rng = random.Random(SEED)
    rng.shuffle(shared)
    n = len(shared)
    n_val = n_test = round(n * 0.15)
    if min(n_val, n_test, n - n_val - n_test) < 1:
        raise ValueError('Too few shared syllables for a three-way split.')
    groups = dict(zip(('train', 'val', 'test'),
                      (shared[:n-n_val-n_test], shared[n-n_val-n_test:n-n_test], shared[n-n_test:])))
    return {part: [(p, label) for label, index in enumerate(indices)
                   for (s, _), p in index.items() if s in set(syllables)]
            for part, syllables in groups.items()}


# Acoustic features (legacy preprocessing retained for checkpoint compatibility).
def load_audio(path, fixed=True):
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    if not len(y):
        raise ValueError(f'Empty recording: {path}')
    if fixed:
        y = np.pad(y[:SR], (0, max(0, SR - len(y))))
    return y


def pitch_track(sound, times, fallback=0.0):
    pitch = call(sound, 'To Pitch', 0.0, FLOOR, CEILING)
    f0 = np.array([call(pitch, 'Get value at time', float(t), 'Hertz', 'Linear') for t in times])
    valid = np.isfinite(f0) & (f0 > 0)
    if not valid.any():
        return np.full(len(times), fallback)
    return np.interp(times, times[valid], f0[valid])


def pad_frames(x):
    return np.pad(x[:FRAMES], ((0, max(0, FRAMES - len(x))), (0, 0)))


def cmvn(x, mask):
    result = (x - x[mask].mean(0)) / (x[mask].std(0) + 1e-6)
    result[~mask] = 0
    return result


def features(path, gain=GAIN):
    # MFCCs are extracted from the zero-padded waveform, as in the old script.
    y = load_audio(path)
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP)
    m = pad_frames(np.concatenate([m, librosa.feature.delta(m),
                                   librosa.feature.delta(m, order=2)], axis=0).T)
    times = np.arange(0, 1, HOP / SR)
    f = pitch_track(parselmouth.Sound(y, sampling_frequency=SR), times)
    f = pad_frames(np.clip((f - FLOOR) / (CEILING - FLOOR), 0, 1)[:, None])
    # Retain the legacy active-frame rule and finite-difference derivatives.
    mask = np.abs(m).sum(1) > 1e-6
    if not mask.any():
        mask[:] = True
    d = np.gradient(f[:, 0])
    f_dynamic = np.column_stack([f[:, 0], d, np.gradient(d)])
    balanced = np.concatenate([cmvn(m, mask), gain * cmvn(f_dynamic, mask)], axis=1)
    return {k: v.astype(np.float32) for k, v in zip(MODELS, (f, m, balanced))}


# Shared Bi-GRU architecture. Parameter names match the recovered checkpoints.
class TemporalAttentionPooling(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(128, 32), nn.Tanh(), nn.Linear(32, 1, bias=False))

    def forward(self, x):
        weights = self.attention(x).softmax(dim=1)
        return (weights * x).sum(dim=1)


class ToneCategorizer(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.GRU(input_dim, 64, num_layers=2, batch_first=True,
                              bidirectional=True, dropout=0.3)
        self.attention_pool = TemporalAttentionPooling()
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 2))

    def forward(self, x, return_embedding=False):
        h = self.attention_pool(self.encoder(x)[0])
        logits = self.classifier(h)
        return (logits, h) if return_embedding else logits


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def make_loaders(split, cache, kind):
    loaders = {}
    for part, tokens in split.items():
        x = torch.from_numpy(np.stack([cache[p][kind] for p, _ in tokens]))
        y = torch.tensor([label for _, label in tokens], dtype=torch.long)
        loaders[part] = DataLoader(TensorDataset(x, y), batch_size=BATCH,
                                   shuffle=part == 'train', generator=torch.Generator().manual_seed(SEED))
    return loaders


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = total = 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
    return loss_sum / total, correct / total


def train_models(indices, out, device, epochs):
    split = split_tokens(indices)
    save_csv(out / 'split.csv', [dict(partition=part, path=str(p), syllable=token_id(p)[0], tone=y+1)
                                 for part, tokens in split.items() for p, y in tokens])
    cache = {p: features(p) for tokens in split.values() for p, _ in tokens}
    models, scores = {}, {}
    for kind, dim in MODELS.items():
        set_seed()
        loaders = make_loaders(split, cache, kind)
        model = ToneCategorizer(dim).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
        best_loss, stale = float('inf'), 0
        path = out / f'{kind}.pt'
        for epoch in range(1, epochs + 1):
            train_loss, _ = run_epoch(model, loaders['train'], device, optimizer)
            val_loss, _ = run_epoch(model, loaders['val'], device)
            scheduler.step(val_loss)
            print(f'{kind} epoch {epoch}: train={train_loss:.4f}, val={val_loss:.4f}', flush=True)
            if val_loss < best_loss:
                best_loss, stale = val_loss, 0
                torch.save(model.state_dict(), path)
            else:
                stale += 1
                if stale >= 8:
                    break
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        loss, acc = run_epoch(model, loaders['test'], device)
        scores[kind] = {'test_loss': loss, 'test_accuracy': acc, 'n_test': len(split['test'])}
        models[kind] = model.eval()
    return models, scores


def load_models(folder, device):
    # Only original state_dict checkpoints with this architecture are supported.
    meta = json.loads((folder / 'mfcc_f0_bal.pt.cfg.json').read_text())
    if not meta['cmvn'] or meta['n_mfcc'] != N_MFCC:
        raise ValueError('Incompatible balanced-feature configuration.')
    gain = float(meta['f0_gain'])
    models = {}
    for kind, dim in MODELS.items():
        model = ToneCategorizer(dim).to(device)
        model.load_state_dict(torch.load(folder / f'{kind}.pt', map_location=device, weights_only=True))
        models[kind] = model.eval()
    return models, gain


# Stimulus construction uses unpadded recordings to preserve host duration.
def sound_from(path):
    return parselmouth.Sound(load_audio(path, fixed=False), sampling_frequency=SR)


def resynthesize(sound, times, values, output):
    if sound.duration <= 0.002 or not np.all(np.isfinite(values)) or np.any(np.asarray(values) <= 0):
        raise ValueError(f'Invalid PSOLA input: {output}')
    manipulation = call(sound, 'To Manipulation', 0.01, FLOOR, CEILING)
    tier = call(manipulation, 'Extract pitch tier')
    call(tier, 'Remove points between', 0, sound.duration)
    for t, f in zip(times, values):
        call(tier, 'Add point', float(t), float(f))
    call([manipulation, tier], 'Replace pitch tier')
    output.parent.mkdir(parents=True, exist_ok=True)
    call(manipulation, 'Get resynthesis (overlap-add)').save(str(output), 'WAV')
    return output


def make_continua(source_dir, out):
    sources = audio_files(source_dir)
    identities = [token_id(p) for p in sources]
    if len(sources) != 10 or len({s for s, _, _ in identities}) != 10 or any(t != 0 for _, t, _ in identities):
        raise ValueError('Provide exactly ten Tone 1 recordings of distinct syllables.')
    result = {}
    for path in sources:
        sound = sound_from(path)
        dur = sound.duration
        pitch = call(sound, 'To Pitch', 0.0, FLOOR, CEILING)
        ref = call(pitch, 'Get mean', dur * 0.1, dur * 0.9, 'Hertz')
        if not np.isfinite(ref) or ref <= 0:
            ref = call(pitch, 'Get mean', 0, 0, 'Hertz')
        # Legacy Tone 2 template: semitone offsets at 5%, 30%, 65%, 95%.
        target = np.array([-3, -5, -1.5, 1.0])
        times = [0.001, dur*.05, dur*.30, dur*.65, dur*.95, dur-.001]
        result[path.stem] = []
        for i, a in enumerate(ALPHA):
            f = ref * 2 ** (a * target / 12)
            result[path.stem].append(resynthesize(sound, times, np.r_[f[0], f, f[-1]],
                                                 out / path.stem / f'continuum_{i:02d}.wav'))
    return result


def read_continua(folder):
    result = {}
    for sub in sorted(p for p in folder.iterdir() if p.is_dir()):
        files = audio_files(sub)
        numbered = []
        for p in files:
            match = re.fullmatch(r'continuum_(\d+)', p.stem)
            if not match:
                raise ValueError(f'Unexpected continuum filename: {p}')
            numbered.append((int(match[1]), p))
        numbered.sort()
        numbers = [i for i, _ in numbered]
        if numbers not in (list(range(10)), list(range(1, 11))):
            raise ValueError(f'Expected ten ordered steps in {sub}')
        result[sub.name] = [p for _, p in numbered]
    if len(result) != 10:
        raise ValueError('Expected ten continuum source folders.')
    return result


def make_chimeras(indices, out, pair_keys=None):
    common = sorted(set(indices[0]) & set(indices[1]))
    if pair_keys:
        names = [s.strip() for s in pair_keys.read_text().splitlines() if s.strip()]
        lookup = {f'{s}_{sp}': (s, sp) for s, sp in common}
        pairs = [lookup[name] for name in names]
    else:
        # The original pair selector took the first matched keys in sorted order.
        pairs = common[:40]
    if len(pairs) != 40 or len(set(pairs)) != 40:
        raise ValueError('Exactly 40 distinct matched pairs are required.')
    result = {}
    relative = np.linspace(0, 1, 40)
    for syllable, speaker in pairs:
        key = f'{syllable}_{speaker}'
        sounds = [sound_from(index[syllable, speaker]) for index in indices]
        contours = [pitch_track(s, relative * s.duration, fallback=150.0) for s in sounds]
        result[key] = {}
        for cond, (env, f0) in CONDITIONS.items():
            host = sounds[env]
            times = np.clip(relative * host.duration, .001, host.duration - .001)
            result[key][cond] = resynthesize(host, times, contours[f0], out / key / f'{cond}.wav')
    return result


def read_chimeras(folder):
    result = {sub.name: {c: sub / f'{c}.wav' for c in CONDITIONS}
              for sub in sorted(folder.iterdir()) if sub.is_dir()}
    if len(result) != 40 or not all(p.is_file() for q in result.values() for p in q.values()):
        raise ValueError('Expected 40 folders, each containing all four chimera WAV files.')
    return result


# Identification and internal representation share the same forward pass.
@torch.no_grad()
def predict(models, paths, device, gain):
    cache = [features(p, gain) for p in paths]
    result = {}
    for kind, model in models.items():
        x = torch.from_numpy(np.stack([f[kind] for f in cache])).to(device)
        logits, h = model(x, return_embedding=True)
        result[kind] = (logits.softmax(1)[:, 1].cpu().numpy(), h.cpu().numpy())
    return result


def linear_crossing(p, x):
    # No synthetic midpoint is returned when no upward crossing is observed.
    for i in range(len(p)-1):
        if p[i] <= .5 <= p[i+1] and p[i+1] > p[i]:
            return float(x[i] + (.5-p[i]) / (p[i+1]-p[i]) * (x[i+1]-x[i]))
    return None


def logistic_boundary(p):
    # Reconstructed fit: two-parameter increasing logistic, fixed 0/1 asymptotes.
    start = linear_crossing(p, ALPHA)
    if start is None:
        return None
    fit = least_squares(lambda q: expit(q[0] * (ALPHA-q[1])) - p,
                        [10, start], bounds=([1e-6, 0], [1000, 1]))
    return float(fit.x[1]) if fit.success else None


def curve_metrics(p):
    changes = np.abs(np.diff(p))
    j = int(np.argmax(changes))
    return dict(p_step_1=float(p[0]), p_step_10=float(p[-1]),
                max_step_change=float(changes[j]), jump_from_step=j+1,
                jump_to_step=j+2, span=float(np.ptp(p)))


def sweeps(p):
    return bool(p.min() < .2 and p.max() > .8)


def identification(models, continua, out, device, gain, representative):
    names = list(continua)
    probabilities = {k: [] for k in MODELS}
    embeddings = {k: [] for k in MODELS}
    rows, source_stats, summary = [], [], {}
    for source, paths in continua.items():
        for kind, (p, h) in predict(models, paths, device, gain).items():
            probabilities[kind].append(p)
            embeddings[kind].append(h)
            rows.extend(dict(model=kind, source=source, step=int(step), alpha=float(a), p_tone2=float(v))
                        for step, a, v in zip(STEPS, ALPHA, p))
            source_stats.append(dict(model=kind, source=source, boundary_alpha=logistic_boundary(p),
                                     sweeps_full_range=sweeps(p), **curve_metrics(p)))
    save_csv(out / 'identification_trials.csv', rows)
    save_csv(out / 'identification_sources.csv', source_stats)
    np.savez_compressed(out / 'embeddings.npz', sources=np.asarray(names),
                        **{k: np.stack(v) for k, v in embeddings.items()})
    for kind in MODELS:
        p = np.stack(probabilities[kind])
        mean, sd = p.mean(0), p.std(0)
        boundaries = [r['boundary_alpha'] for r in source_stats if r['model'] == kind
                      and r['boundary_alpha'] is not None]
        example = p[names.index(representative)]
        summary[kind] = dict(**curve_metrics(mean), boundary_mean=float(np.mean(boundaries)) if boundaries else None,
                             boundary_sd=float(np.std(boundaries)) if boundaries else None,
                             n_valid_boundaries=len(boundaries), n_sources=len(names),
                             n_full_range=sum(sweeps(row) for row in p), mean_p=mean.tolist(), sd_p=sd.tolist(),
                             representative=dict(source=representative, sweeps_full_range=sweeps(example),
                                                 **curve_metrics(example)))
        fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout='constrained')
        for ax, v, title in zip(axes, (example, mean), (representative, 'Mean across 10 syllables')):
            ax.plot(STEPS, v, 'o-', color=COLORS[kind])
            ax.axhline(.5, color='gray', ls='--', lw=.8)
            ax.set(xlabel='Continuum step', ylabel='P(Tone 2)', title=title, xticks=STEPS, ylim=(-.03, 1.03))
        axes[1].fill_between(STEPS, np.clip(mean-sd, 0, 1), np.clip(mean+sd, 0, 1), color=COLORS[kind], alpha=.2)
        fig.suptitle(LABELS[kind])
        fig.savefig(out / f'identification_{kind}.png', dpi=300)
        plt.close(fig)
    return summary, embeddings


def distance_profile(h, k, metric):
    a, b = h[:-k], h[k:]
    if metric == 'cosine':
        return 1 - (a*b).sum(-1) / (np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1)+1e-8)
    return np.linalg.norm(a-b, axis=-1)


def cp_index(x, d, boundary):
    # Legacy rule: nearest boundary midpoint / mean excluding that point and its neighbors.
    if boundary is None:
        return None
    j = int(np.argmin(np.abs(x-boundary)))
    within = d[np.abs(np.arange(len(d))-j) > 1]
    return float(d[j]/within.mean()) if len(within) and within.mean() > 0 else None


def discrimination(ident, embeddings, out):
    # Legacy shared reference is the crossing of the pooled F0 identification curve.
    ref = linear_crossing(ident['f0']['mean_p'], STEPS)
    summary, rows = {}, []
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), layout='constrained')
    for r, metric in enumerate(('cosine', 'euclidean')):
        for c, k in enumerate((1, 2)):
            ax = axes[r, c]
            x = STEPS[:-k] + k/2
            for kind, hs in embeddings.items():
                d = np.stack([distance_profile(h, k, metric) for h in hs])
                mean, sd = d.mean(0), d.std(0)
                summary.setdefault(kind, {})[f'{metric}_k{k}'] = dict(
                    cp_index=cp_index(x, mean, ref), peak_step=float(x[np.argmax(mean)]))
                rows.extend(dict(model=kind, metric=metric, k=k, midpoint=float(t),
                                 mean_distance=float(m), sd_distance=float(s)) for t, m, s in zip(x, mean, sd))
                ax.plot(x, mean, 'o-', color=COLORS[kind], label=LABELS[kind])
                ax.fill_between(x, mean-sd, mean+sd, color=COLORS[kind], alpha=.15)
            if ref is not None:
                ax.axvline(ref, color='gray', ls='--', lw=1)
            ax.set(title=f'{metric.capitalize()}, k = {k}', xlabel='Continuum midpoint', ylabel='Distance', xticks=STEPS)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(out / 'discrimination.png', dpi=300)
    plt.close(fig)
    save_csv(out / 'discrimination_profiles.csv', rows)
    return {'reference_boundary_step': ref, 'models': summary}


def cue_conflict(models, chimeras, out, device, gain):
    rows, summary = [], {}
    probabilities = {kind: {c: [] for c in CONDITIONS} for kind in MODELS}
    for pair, quartet in chimeras.items():
        for kind, (p, _) in predict(models, list(quartet.values()), device, gain).items():
            for cond, value in zip(quartet, p):
                env, f0 = CONDITIONS[cond]
                pred = int(value >= .5)
                probabilities[kind][cond].append(float(value))
                rows.append(dict(model=kind, pair=pair, condition=cond, envelope_tone=env+1,
                                 f0_tone=f0+1, p_tone2=float(value), predicted_tone=pred+1,
                                 follows_f0=pred == f0, follows_envelope=pred == env))
    save_csv(out / 'cue_conflict_trials.csv', rows)
    for kind, p in probabilities.items():
        conflict = [r for r in rows if r['model'] == kind and r['f0_tone'] != r['envelope_tone']]
        congruent = [r for r in rows if r['model'] == kind and r['f0_tone'] == r['envelope_tone']]
        summary[kind] = dict(n_conflict=len(conflict), n_congruent=len(congruent),
                             congruent_accuracy=float(np.mean([r['follows_f0'] for r in congruent])),
                             follow_f0=float(np.mean([r['follows_f0'] for r in conflict])),
                             follow_envelope=float(np.mean([r['follows_envelope'] for r in conflict])),
                             mean_p={c: float(np.mean(v)) for c, v in p.items()},
                             sd_p={c: float(np.std(v)) for c, v in p.items()})
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), layout='constrained', width_ratios=[2.4, 1, 1, 1])
    x = np.arange(3)
    for offset, key, label, color in [(-.18, 'follow_f0', 'F0', '#0072B2'), (.18, 'follow_envelope', 'Envelope', '#D55E00')]:
        axes[0].bar(x+offset, [summary[k][key] for k in MODELS], .36, label=label, color=color)
    axes[0].set(xticks=x, xticklabels=['F0', 'MFCC', 'Balanced'], ylabel='Cue-following proportion', ylim=(0, 1.08))
    axes[0].legend(fontsize=8)
    for ax, kind in zip(axes[1:], MODELS):
        matrix = np.zeros((2, 2))
        for cond, (env, f0) in CONDITIONS.items():
            matrix[env, f0] = summary[kind]['mean_p'][cond]
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap='Blues')
        for i, j in np.ndindex(2, 2):
            ax.text(j, i, f'{matrix[i,j]:.2f}', ha='center', va='center', color='white' if matrix[i,j] > .55 else 'black')
        ax.set(title=LABELS[kind], xlabel='F0 tone', xticks=[0, 1], xticklabels=['T1', 'T2'],
               yticks=[0, 1], yticklabels=['T1', 'T2'], ylabel='Envelope tone')
    fig.colorbar(im, ax=axes[1:], shrink=.65, label='Mean P(Tone 2)')
    fig.savefig(out / 'cue_conflict.png', dpi=300)
    plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tone1-dir', type=Path)
    parser.add_argument('--tone2-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, default=Path('results'))
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--models-dir', type=Path, help='Reuse existing checkpoints; do not report new test accuracy.')
    cont = parser.add_mutually_exclusive_group(required=True)
    cont.add_argument('--source-dir', type=Path, help='Ten original Tone 1 source recordings.')
    cont.add_argument('--continuum-dir', type=Path, help='Reuse ten existing continuum folders.')
    parser.add_argument('--chimera-dir', type=Path, help='Reuse 40 existing chimera folders.')
    parser.add_argument('--pair-keys', type=Path, help='Text file with 40 syllable_speaker keys, one per line.')
    parser.add_argument('--representative', help='Continuum folder name for the representative /a/ token.')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive.')
    if (not args.models_dir or not args.chimera_dir) and not (args.tone1_dir and args.tone2_dir):
        parser.error('Both tone directories are required for training or chimera generation.')
    if args.pair_keys and args.chimera_dir:
        parser.error('--pair-keys applies only when generating chimeras.')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9})
    indices = indexed_tokens(args.tone1_dir, args.tone2_dir) if args.tone1_dir and args.tone2_dir else None
    continua = read_continua(args.continuum_dir) if args.continuum_dir else make_continua(args.source_dir, out / 'continuum')
    chimeras = read_chimeras(args.chimera_dir) if args.chimera_dir else make_chimeras(indices, out / 'chimera_stimuli', args.pair_keys)
    representative = args.representative
    if not representative:
        candidates = [s for s in continua if re.match(r'^a1(?:_|$)', s, re.I) or s.lower() in ('a', 'a1')]
        if len(candidates) != 1:
            parser.error('Specify --representative with the exact /a/ continuum folder name.')
        representative = candidates[0]
    if representative not in continua:
        parser.error('--representative must match a continuum source folder.')
    save_json(out / 'stimuli.json', {'continuum': {s: [str(p.resolve()) for p in paths] for s, paths in continua.items()},
                                    'chimera': {s: {c: str(p.resolve()) for c, p in paths.items()} for s, paths in chimeras.items()}})
    if args.models_dir:
        models, gain = load_models(args.models_dir, device)
        scores = None
    else:
        gain = GAIN
        models, scores = train_models(indices, out, device, args.epochs)
        save_json(out / 'mfcc_f0_bal.pt.cfg.json', {'f0_gain': gain, 'cmvn': True, 'n_mfcc': N_MFCC})
    ident, embeddings = identification(models, continua, out, device, gain, representative)
    disc = discrimination(ident, embeddings, out)
    conflict = cue_conflict(models, chimeras, out, device, gain)
    save_json(out / 'summary.json', {'natural_test': scores, 'identification': ident,
                                    'discrimination': disc, 'cue_conflict': conflict})
    save_csv(out / 'summary_across_probes.csv', [dict(model=kind,
        test_accuracy=scores[kind]['test_accuracy'] if scores else None,
        max_step_change=ident[kind]['max_step_change'], boundary_alpha=ident[kind]['boundary_mean'],
        boundary_sd=ident[kind]['boundary_sd'], follow_f0=conflict[kind]['follow_f0'],
        cp_index=disc['models'][kind]['cosine_k1']['cp_index']) for kind in MODELS])
    print(f'Results saved to {out.resolve()}')


if __name__ == '__main__':
    main()

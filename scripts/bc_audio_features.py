"""Check a modern port of the 55 consumed Bailando features against native mHO5."""
from pathlib import Path
import json

import librosa
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/bc_exploration'


def features(path):
    signal, rate = sf.read(path, always_2d=True, dtype='float32')
    assert rate == 48000
    y = resample_poly(signal.mean(axis=1), 16, 25)
    sr = 30720
    mel = librosa.feature.melspectrogram(y=y, sr=sr)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel, ref=np.max))
    harmonic, percussive = librosa.effects.hpss(y)
    chroma = librosa.feature.chroma_cqt(y=harmonic, sr=sr, n_octaves=7)
    onset = librosa.onset.onset_strength(y=percussive, sr=sr, aggregate=np.median)
    _, events = librosa.beat.beat_track(onset_envelope=onset, sr=sr)
    beats = np.zeros_like(onset)
    beats[events] = 1
    # Bailando consumes just the first (lag-zero) row of its 384-channel tempogram.
    tempo = librosa.feature.tempogram(onset_envelope=onset, sr=sr)
    return np.vstack([mfcc, librosa.feature.delta(mfcc, width=3), chroma, onset, beats, tempo[0]]).T


def main():
    cfg = json.loads((ROOT/'configs/smoke_batch01.json').read_text())
    ref = np.array(json.loads((ROOT/cfg['external_features']).read_text())['music_array'])[:, :55]
    actual = features(ROOT/cfg['audio'])
    n = min(len(ref), len(actual))
    compare = {}
    for name, part in [('mfcc',slice(0,20)),('delta',slice(20,40)),('chroma',slice(40,52)),
                       ('onset',slice(52,53)),('beat',slice(53,54)),('tempogram_lag0',slice(54,55))]:
        diff = actual[:n,part] - ref[:n,part]
        compare[name] = dict(mae=float(np.abs(diff).mean()), max_abs=float(np.abs(diff).max()))
    native = set(np.flatnonzero(ref[:n,53]))
    modern = set(np.flatnonzero(actual[:n,53]))
    output = features(DATA/'001_slice_0.wav')[:720]
    assert output.shape == (720,55) and np.isfinite(output).all()
    np.save(DATA/'001_features.npy', output.astype('float32'))
    result = dict(librosa=librosa.__version__, native_frames=len(ref), modern_frames=len(actual),
                  channels=compare, native_beats=len(native), modern_beats=len(modern),
                  exact_shared_beat_frames=len(native & modern), external_shape=list(output.shape),
                  external_beats=int(output[:,53].sum()))
    (ROOT/'reports/bc_exploration/audio_features.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()

"""Prepare first-prespecified FineDance test excerpts, without running any policy."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import requests
from scipy.signal import correlate, resample_poly
import soundfile as sf

from scripts.bc_audio_features import features
from scripts.track_a_results import CFG, ROOT, REPORT, read, sha, write


def extend_audio(left, right, rate):
    """Find an exact PCM overlap on the 60 Hz grid, including partial-slice strides."""
    frame = rate//60
    candidates = []
    # Downsample only to find candidate lags. Verify the full multichannel overlap.
    length = len(right)
    tail = left[-length:]
    probe = right[:rate,0][::8].astype(np.float64)
    if np.std(probe)>0:
        corr = correlate(tail[::8,0].astype(np.float64),probe,mode='valid',method='fft')
        candidates.extend([int(np.argmax(corr))*8])
    candidates.extend(range(frame,length-rate+1,frame))
    for offset in dict.fromkeys(candidates):
        if offset>0 and length-offset>=rate and np.array_equal(tail[offset:],right[:length-offset]):
            return np.concatenate((left,right[length-offset:])), length-offset
    raise ValueError('No verifiable nontrivial overlap between consecutive source slices')


def fingerprint_screen(result, base):
    # Check exact or near-identical waveforms across domains, allowing a time shift.
    from itertools import combinations
    split = read(ROOT/'configs/bc_exploration_split.json')['records_by_song']
    def mono(path):
        data, rate = sf.read(path, always_2d=True)
        assert rate == 48000
        return resample_poly(data.mean(axis=1), 1, 48)
    inputs = {s:mono(ROOT/'data/bc_exploration'/(s+'.wav')) for s in split['adaptation']}
    clips = {s:mono(base/(s+'_slice_0.wav')) for s in result}
    def peak(needle, haystack):
        query = needle[3000:9000]
        query = query-query.mean()
        length = len(query)
        cs = np.r_[0.,np.cumsum(haystack)]
        sq = np.r_[0.,np.cumsum(haystack**2)]
        energy = sq[length:] - sq[:-length] - (cs[length:]-cs[:-length])**2/length
        energy = np.maximum(energy,0)
        valid = energy > energy.max()*1e-6
        corr = correlate(haystack,query,mode='valid',method='fft')
        return float(np.max(np.abs(corr[valid])/np.sqrt(energy[valid]*np.dot(query,query))))
    result = {s:{a:peak(c,x) for a,x in inputs.items()} for s,c in clips.items()}
    within = {s+'_'+t:peak(clips[s],clips[t]) for s,t in combinations(sorted(clips),2)}
    write(REPORT/'external_waveform_check.json',dict(sample_rate=1000,query_seconds=[3,9],
          external_to_adaptation=result,within_external=within))


def main():
    spec = read(CFG)['finedance']
    manifest = ROOT/'data/bc_exploration/test_dance.json'
    assert sha(manifest)==read(ROOT/'reports/bc_exploration/inventory.json')['finedance']['manifests']['test']['sha256']
    rows = read(manifest)['data_list']
    base = ROOT/'runs/track_a/external'
    base.mkdir(parents=True,exist_ok=True)
    result = {}
    for song in spec['performance_ids']:
        entry = dict(slices=[],overlap_samples=[],source_release=spec['source_release'])
        signal = None
        idx = spec['first_slice']
        while signal is None or len(signal)<21*48000:
            key = 'finedance_%s_slice_%d' % (song,idx)
            row = rows[key]
            url = 'https://huggingface.co/datasets/ZeyuLing/MotionHub/resolve/'+spec['source_release']+'/'+row['music_path']
            wav = base/Path(row['music_path']).name
            if not wav.exists():
                response = requests.get(url,timeout=(12,45))
                response.raise_for_status()
                tmp = wav.with_suffix('.part')
                tmp.write_bytes(response.content)
                sf.info(tmp)
                tmp.replace(wav)
            data,rate = sf.read(wav,always_2d=True,dtype='int32')
            assert rate==48000 and abs(len(data)/rate-row['duration'])<=1/60
            entry['slices'].append(dict(key=key,url=url,sha256=sha(wav),samples=len(data)))
            if signal is None:
                signal=data
            else:
                signal,overlap = extend_audio(signal,data,rate)
                entry['overlap_samples'].append(overlap)
            idx+=1
        with TemporaryDirectory() as directory:
            assembled = Path(directory)/'excerpt.wav'
            sf.write(assembled,signal,rate,subtype='PCM_32')
            native = features(assembled).astype(np.float32)
        assert native.shape[1]==55 and len(native)>=1208 and np.isfinite(native).all()
        path = base/(song+'.npy')
        np.save(path,native)
        entry.update(feature_sha256=sha(path),shape=list(native.shape),sample_rate=rate,
                     assembled_samples=len(signal),genre=rows['finedance_'+song+'_slice_0']['genre'])
        result[song]=entry
    assert len({v['feature_sha256'] for v in result.values()})==len(result)
    write(base/'manifest.json',result)
    write(REPORT/'external_sources.json',result)
    fingerprint_screen(result, base)

    print('Prepared',list(result))


if __name__=='__main__':
    main()

"""Bounded numeric and PCM data preparation with explicit provenance and splits."""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split


def digest(value):
    return hashlib.sha256(value if isinstance(value, bytes) else json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def audio_features(raw):
    import wave
    with wave.open(io.BytesIO(raw), 'rb') as source:
        rate, width, channels, frames = source.getframerate(), source.getsampwidth(), source.getnchannels(), source.getnframes()
        if width != 2 or channels not in (1, 2) or not 4000 <= rate <= 48000 or not 128 <= frames <= rate * 10:
            raise ValueError('WAV must be 16-bit PCM, mono/stereo, 4-48kHz, at most 10 seconds')
        values = np.frombuffer(source.readframes(frames), dtype='<i2').astype(float).reshape(-1, channels).mean(axis=1) / 32768
    spectrum = np.abs(np.fft.rfft(values))
    frequencies = np.fft.rfftfreq(len(values), 1 / rate)
    total = spectrum.sum() + 1e-12
    bands = [float(spectrum[(frequencies >= low) & (frequencies < high)].sum() / total) for low, high in ((0, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 24001))]
    return [float(np.sqrt(np.mean(values ** 2))), float(np.mean(np.diff(np.signbit(values)) != 0)), float((spectrum * frequencies).sum() / total / rate), *bands]


def prepare(plan, config, emit=lambda event: None):
    kind, task = plan['adapter'], plan['task']
    history, removed = [], 0
    if kind == 'wine':
        wine = load_wine()
        X, y, names, classes = wine.data.copy(), wine.target.copy(), list(wine.feature_names), list(wine.target_names)
        source = {'title': 'UCI Wine via scikit-learn packaged data', 'url': 'https://archive.ics.uci.edu/dataset/109/wine', 'license': 'CC BY 4.0', 'license_status': 'documented_source_license', 'labels': 'expert cultivar labels'}
    elif kind == 'audio':
        records = config.get('audio_records', [])
        acquisitions = []
        if plan.get('builtin_audio'):
            from .knowledge import bounded_fetch
            cache = Path(__file__).resolve().parents[1] / 'data' / 'platform10-fsdd'
            cache.mkdir(parents=True, exist_ok=True)
            records = []
            for label in ('0','1'):
                for index in range(30):
                    name = f'{label}_jackson_{index}.wav'
                    url = 'https://raw.githubusercontent.com/Jakobovski/free-spoken-digit-dataset/26eb9aaf76e81b692f806f9140c2d2777410d7a1/recordings/' + name
                    path = cache / name
                    cached = path.exists()
                    raw = path.read_bytes() if cached else bounded_fetch(url)
                    if len(raw) > 2_000_000:
                        raise ValueError('Cached WAV exceeds the bounded material limit')
                    # Parse before persisting; never cache an HTML error as audio.
                    audio_features(raw)
                    path.write_bytes(raw)
                    records.append({'label':label, 'wav_base64':base64.b64encode(raw).decode()})
                    acquisitions.append({'url':url,'sha256':digest(raw),'bytes':len(raw),'recording':name,'speaker':'jackson','index':index})
                    emit({'type':'data_acquisition','source':'FSDD','downloaded':len(records),'total':60,'cached':cached})
        if not 30 <= len(records) <= 300:
            raise ValueError('Supply 30 to 300 labeled WAV recordings')
        if sum(len(record.get('wav_base64','')) for record in records) > 8_000_000:
            raise ValueError('Combined WAV upload exceeds 8 MB encoded limit')
        X, labels, identities = [], [], set()
        for record in records:
            raw = base64.b64decode(record['wav_base64'], validate=True)
            if len(raw) > 2_000_000:
                raise ValueError('WAV is too large')
            key = digest(raw)
            if key in identities:
                raise ValueError('Duplicate WAV recording; provide independent recordings')
            identities.add(key)
            X.append(audio_features(raw))
            labels.append(str(record['label']))
        classes, y = np.unique(labels, return_inverse=True)
        classes, X, names = classes.tolist(), np.asarray(X), ['rms', 'zero_crossings', 'centroid', 'band_0', 'band_1', 'band_2', 'band_3', 'band_4']
        source = {'title': 'Owner supplied WAV', 'license': 'owner_attestation', 'license_status': 'owner_asserted_not_independently_verified', 'labels': 'owner supplied; unverified correctness'}
        if acquisitions:
            source = {'title':'Free Spoken Digit Dataset: digits 0/1, speaker Jackson, recordings 0-29',
                      'url':'https://github.com/Jakobovski/free-spoken-digit-dataset', 'license':'CC BY-SA 4.0',
                      'license_status':'explicit_source_license_with_attribution_sharealike_obligations',
                      'attribution':'Zohar Jackson and FSDD contributors', 'labels':'digit labels from upstream recording filenames',
                      'commit':'26eb9aaf76e81b692f806f9140c2d2777410d7a1', 'materials':acquisitions,
                      'limitations':'Only two spoken digits by one speaker. No unseen-speaker or engine-fault claim.'}
    else:
        text = config.get('csv_text', '')
        series_source = None
        if plan.get('builtin_series'):
            from .knowledge import bounded_fetch
            cache = Path(__file__).resolve().parents[1] / 'data' / 'platform10-noaa'
            cache.mkdir(parents=True, exist_ok=True)
            path = cache / 'co2_mm_mlo.txt'
            url = 'https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.txt'
            raw = path.read_bytes() if path.exists() else bounded_fetch(url)
            observations = [line.split() for line in raw.decode().splitlines() if line.strip() and not line.startswith('#')]
            observations = [row for row in observations if 1990 <= int(row[0]) <= 2019]
            if len(observations) != 360 or any(float(row[3]) <= 0 for row in observations):
                raise ValueError('NOAA 1990-2019 data must contain 360 valid monthly observations')
            path.write_bytes(raw)
            text = 'value\n' + '\n'.join(row[3] for row in observations)
            series_source = {'title':'NOAA GML Mauna Loa monthly CO2 1990-2019', 'url':url,
                             'license':'NOAA GML freely available public scientific data; citation requested',
                             'license_status':'source_public_use_policy_no_standard_spdx_license', 'sha256':digest(raw),
                             'attribution':'Xin Lan NOAA/GML and Ralph Keeling Scripps Institution of Oceanography',
                             'policy_url':'https://gml.noaa.gov/ccgg/trends/data.html',
                             'labels':'instrumental monthly mean CO2; next-observation target',
                             'limitations':'Scientific local forecasting example; not electricity consumption forecasting'}
            emit({'type':'data_acquisition','source':'NOAA GML','observations':360,'sha256':digest(raw)})
        if not isinstance(text, str) or len(text.encode()) > 1_000_000:
            raise ValueError('CSV must be at most 1 MB')
        reader = csv.DictReader(io.StringIO(text))
        names = list(reader.fieldnames or [])
        target = config.get('target') or (names[-1] if names else '')
        if target not in names or len(names) != len(set(names)) or not 1 <= len(names) <= 65:
            raise ValueError('CSV needs unique headers and an existing target column')
        rows = list(reader)
        if len(rows) > 5000:
            raise ValueError('At most 5000 CSV rows are supported')
        if any(None in row or any(value is None or not value.strip() for value in row.values()) for row in rows):
            raise ValueError('CSV rows must match the header and contain no missing fields')
        if kind == 'timeseries':
            values = np.asarray([float(row[target]) for row in rows])
            window = 8
            X = np.asarray([values[i-window:i] for i in range(window, len(values))])
            y, names, classes = values[window:], [f'lag_{j}' for j in range(window, 0, -1)], []
            history.append({'operation': 'lag_window', 'window': window, 'input_order': 'owner_asserted_chronological'})
        else:
            names.remove(target)
            if not names:
                raise ValueError('CSV requires at least one feature besides target')
            X = np.asarray([[float(row[name]) for name in names] for row in rows])
            labels = [row[target] for row in rows]
            if task == 'classification':
                classes, y = np.unique(labels, return_inverse=True)
                classes = classes.tolist()
            else:
                y, classes = np.asarray(labels, float), []
        source = {'title': 'Owner supplied chronological CSV' if kind == 'timeseries' else 'Owner supplied CSV', 'license': 'owner_attestation', 'license_status': 'owner_asserted_not_independently_verified', 'labels': 'owner supplied; unverified correctness'}
        if series_source:
            source = series_source
    X, y = np.asarray(X, float), np.asarray(y)
    if X.ndim != 2 or X.shape[1] > 64 or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('Features and targets must be bounded finite numeric data')
    if np.max(np.abs(X), initial=0) > 1e12 or np.max(np.abs(y), initial=0) > 1e12:
        raise ValueError('Numeric magnitude exceeds safe training bound')
    X[X == 0] = 0.0  # Canonicalize negative zero before content-hash deduplication.
    # Identical feature vectors cannot occur on opposite sides of a random split.
    if kind != 'timeseries' and not plan.get('builtin_audio'):
        seen, keep = {}, []
        for i, row in enumerate(X):
            key = digest(row.tolist())
            if key in seen:
                if y[seen[key]] != y[i]:
                    raise ValueError('Conflicting labels for identical features')
                removed += 1
            else:
                seen[key] = i
                keep.append(i)
        X, y = X[keep], y[keep]
    if len(X) < (80 if kind == 'timeseries' else 30):
        raise ValueError('Insufficient independent rows after cleaning')
    if task == 'classification':
        labels, counts = np.unique(y, return_counts=True)
        if not 2 <= len(labels) <= 20 or counts.min() < 8:
            raise ValueError('Classification needs 2-20 classes with at least 8 independent examples per class')
    if plan.get('builtin_audio'):
        # Preserve the source's official 0-4 test rule; 22-29 are validation.
        splits = {'train': np.asarray([i for i in range(len(X)) if 5 <= i % 30 < 22]),
                  'validation': np.asarray([i for i in range(len(X)) if i % 30 >= 22]),
                  'test': np.asarray([i for i in range(len(X)) if i % 30 < 5])}
        policy = 'upstream_recordings_0_to_4_test_22_to_29_validation'
    elif kind == 'timeseries':
        a, b = int(len(X) * .6), int(len(X) * .8)
        splits = {'train': np.arange(a - 8), 'validation': np.arange(a, b - 8), 'test': np.arange(b, len(X))}
        policy = 'chronological_with_window_embargo'
    else:
        train, test = train_test_split(np.arange(len(X)), test_size=.2, random_state=plan['seed'], stratify=y if task == 'classification' else None)
        train, validation = train_test_split(train, test_size=.25, random_state=plan['seed'], stratify=y[train] if task == 'classification' else None)
        splits, policy = {'train': train, 'validation': validation, 'test': test}, 'stratified_deduplicated' if task == 'classification' else 'random_deduplicated'
    fingerprint = digest({'features': X.tolist(), 'targets': y.tolist()})
    history += [{'operation': 'exact_feature_deduplication', 'removed': removed}, {'operation': 'split_before_training', 'policy': policy}, {'operation': 'standardization_fit_on_train_only'}]
    manifest = {'version': 1, 'fingerprint': fingerprint, 'rows': len(X), 'features': names, 'classes': classes,
                'synthetic': False, 'source': source, 'history': history, 'split_policy': policy,
                'split_indices': {key: value.tolist() for key, value in splits.items()},
                'all_row_keys': [digest(row.tolist()) for row in X],
                'holdout_keys': [digest(X[i].tolist()) for i in splits['test']],
                'quality': {'finite': True, 'removed_duplicates': removed, 'label_confidence': 'source_or_owner_labels_not_automatically_verified', 'augmentation': 'none', 'diversity': 'not_established_beyond_class_counts'},
                'class_counts': {str(label): int((y == label).sum()) for label in np.unique(y)} if task == 'classification' else {}}
    return {'X': X, 'y': y, 'splits': splits, 'manifest': manifest}

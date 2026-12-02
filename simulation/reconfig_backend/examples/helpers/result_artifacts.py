"""Completion records for freshly evaluated results; archived tables lack these."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def marker(path):
    return Path(str(path) + '.complete.json')


def invalidate(path):
    marker(path).unlink(missing_ok=True)


def complete(path, **metadata):
    path = Path(path)
    record = dict(metadata, sha256=digest(path), completed_at=datetime.now(timezone.utc).isoformat())
    temporary = Path(str(marker(path)) + '.tmp')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(marker(path))


def require_complete(path):
    path = Path(path)
    try:
        record = json.loads(marker(path).read_text())
        if record['sha256'] != digest(path):
            raise ValueError('result changed after completion')
    except (OSError, KeyError, ValueError) as error:
        raise RuntimeError(f'No valid completed evaluation for {path}; rerun its sweep. ({error})') from error
    return record


def require_baselines(eps, ideal, realtime, provision, path):
    if eps is None or ideal is None or not realtime or realtime.keys() != provision.keys():
        raise RuntimeError(f'Incomplete EPS/Ideal/Opus/provisioning data in {path}; rerun with --include-analytical.')

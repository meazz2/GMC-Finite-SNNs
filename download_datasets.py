"""Download public research datasets into this workspace, with provenance.

Only fixed UCI and official Fashion-MNIST URLs are contacted. Existing local
MNIST data are reused separately. No accounts, credentials, or uploads are used.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import io
import json
import ssl
import subprocess
import urllib.request
import urllib.error
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data' / 'paper_raw'
FASHION_MD5 = {
    'train-images-idx3-ubyte.gz': '8d4fb7e6c68d591d4c3dfef9ec88bf0d',
    'train-labels-idx1-ubyte.gz': '25c81989df183df01b3e8a0aad5dffbe',
    't10k-images-idx3-ubyte.gz': 'bef4ecab320f06d8554ea6380940ec79',
    't10k-labels-idx1-ubyte.gz': 'bb300cfdad3c16e7a12a480ee83cd310',
}


def fetch(url, destination, expected_md5=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        content = destination.read_bytes()
    else:
        request = urllib.request.Request(url, headers={'User-Agent': 'ResearchDatasetReproduction/1.0'})
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                content = response.read(60 * 1024 * 1024 + 1)
        except urllib.error.URLError as error:
            if not isinstance(error.reason, ssl.SSLError):
                raise
            # Windows curl uses the current OS certificate store. This fallback
            # retains TLS verification; no insecure option is ever supplied.
            temporary = destination.with_name(destination.name + '.download')
            subprocess.run(['curl.exe', '--fail', '--location', '--show-error',
                '--connect-timeout', '20', '--max-time', '90', '--max-filesize',
                str(60 * 1024 * 1024), url, '--output', str(temporary)], check=True)
            content = temporary.read_bytes()
            temporary.unlink()
        if len(content) > 60 * 1024 * 1024:
            raise ValueError('Unexpected dataset size')
        if expected_md5 and hashlib.md5(content).hexdigest() != expected_md5:
            raise ValueError(f'Published checksum mismatch: {destination.name}')
        destination.write_bytes(content)
    if expected_md5 and hashlib.md5(content).hexdigest() != expected_md5:
        raise ValueError(f'Cached checksum mismatch: {destination.name}')
    print(f'{destination.relative_to(ROOT)}: {len(content):,} bytes', flush=True)
    return content, {'url': url, 'path': str(destination.relative_to(ROOT)),
        'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest(),
        'published_md5': expected_md5}


def main():
    records = []
    for name, md5 in FASHION_MD5.items():
        url = 'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/' + name
        _, record = fetch(url, DEST / 'fashion_mnist' / name, md5)
        records.append(record)
    for dataset, identifier in [('energy', 242), ('concrete', 165)]:
        _, record = fetch(f'https://archive.ics.uci.edu/static/public/{identifier}/data.csv',
                          DEST / dataset / 'data.csv')
        records.append(record)
    content, record = fetch('https://archive.ics.uci.edu/static/public/80/optical%2Brecognition%2Bof%2Bhandwritten%2Bdigits.zip',
                            DEST / 'optdigits' / 'optdigits.zip')
    records.append(record)
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        for name in ('optdigits.tra', 'optdigits.tes'):
            matches = [n for n in archive.namelist() if Path(n).name == name]
            if len(matches) != 1:
                raise ValueError(f'Expected exactly one {name} in archive')
            data = archive.read(matches[0])
            path = DEST / 'optdigits' / name
            if path.exists() and path.read_bytes() != data:
                raise ValueError(f'Existing extracted file changed: {name}')
            path.write_bytes(data)
            records.append({'archive': record['path'], 'member': matches[0],
                'path': str(path.relative_to(ROOT)), 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)})
    manifest = {'retrieved_at_utc': datetime.now(timezone.utc).isoformat(), 'files': records,
        'sources': {
            'fashion_mnist': 'https://github.com/zalandoresearch/fashion-mnist',
            'energy': 'https://doi.org/10.24432/C51307',
            'concrete': 'https://doi.org/10.24432/C5PK67',
            'optdigits': 'https://doi.org/10.24432/C50P49'},
        'purpose': 'Public benchmark data for the Gaussian moment propagation paper; no uploads.'}
    (DEST / 'provenance.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

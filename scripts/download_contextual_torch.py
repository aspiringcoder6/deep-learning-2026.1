"""Download the official CUDA wheel to a persistent, resumable local file.

Uses the published PyTorch simple index and its SHA-256 hash. The large wheel
never passes through pip's temporary unpack directory during download.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import zipfile
from email.parser import Parser
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, unquote, urljoin, urlsplit, urlunsplit

VERSION = '2.11.0+cu126'
INDEX = 'https://download.pytorch.org/whl/cu126/torch/'
OFFICIAL_HOSTS = {'download.pytorch.org', 'download-r2.pytorch.org'}


def wheel_name():
    major, minor = sys.version_info[:2]
    if (major, minor) not in ((3, 11), (3, 12), (3, 13)):
        raise ValueError('Use Python 3.11, 3.12 or 3.13 (Windows x64).')
    tag = f'cp{major}{minor}'
    return f'torch-{VERSION}-{tag}-{tag}-win_amd64.whl'


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            href = dict(attrs).get('href')
            if href:
                self.hrefs.append(href)


def parse_spec(html, name):
    parser = Links()
    parser.feed(html)
    matches = []
    for href in parser.hrefs:
        u = urlsplit(urljoin(INDEX, href))
        if u.scheme != 'https' or u.hostname not in OFFICIAL_HOSTS:
            continue
        if unquote(u.path.rsplit('/', 1)[-1]) != name:
            continue
        digest = parse_qs(u.fragment).get('sha256', [''])[0].lower()
        if not re.fullmatch(r'[0-9a-f]{64}', digest):
            continue
        matches.append({'filename': name, 'sha256': digest,
                        'url': urlunsplit((u.scheme, u.netloc, u.path, u.query, ''))})
    if not matches or any(item != matches[0] for item in matches[1:]):
        raise RuntimeError('Could not find one matching hashed CUDA wheel on the official index.')
    return matches[0]


def retry_locked(operation):
    """Retry transient Windows sharing/permission errors, without disabling security tools."""
    waits = (2, 4, 8, 12, 20)
    for attempt in range(len(waits) + 1):
        try:
            return operation()
        except OSError as error:
            if not isinstance(error, PermissionError) and getattr(error, 'winerror', None) not in (32, 33):
                raise
            if attempt == len(waits):
                raise
            print(f'File is temporarily locked; retrying in {waits[attempt]} seconds...', flush=True)
            time.sleep(waits[attempt])


def file_sha256(path):
    def read():
        digest = hashlib.sha256()
        with Path(path).open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b''):
                digest.update(block)
        return digest.hexdigest()
    return retry_locked(read)


def verify_wheel(path, *, name=None):
    """Check archive metadata and CUDA DLL without extracting or executing it."""
    path = Path(path)
    name = name or wheel_name()
    tag = '-'.join(name.removesuffix('.whl').split('-')[-3:])

    def inspect():
        with zipfile.ZipFile(path) as wheel:
            names = set(wheel.namelist())
            metadata_files = [n for n in names if n.startswith('torch-') and n.endswith('.dist-info/METADATA')]
            if len(metadata_files) != 1:
                raise ValueError('Not a PyTorch wheel archive.')
            meta_file = metadata_files[0]
            metadata = Parser().parsestr(wheel.read(meta_file).decode('utf-8'))
            wheel_meta = Parser().parsestr(wheel.read(meta_file.removesuffix('METADATA') + 'WHEEL').decode('utf-8'))
            if metadata.get('Name', '').lower() != 'torch' or metadata.get('Version') != VERSION:
                raise ValueError('Wheel is not the pinned CUDA PyTorch version.')
            if tag not in wheel_meta.get_all('Tag', []):
                raise ValueError('Wheel ABI/platform does not match the selected interpreter.')
            if 'torch/lib/torch_cuda.dll' not in names:
                raise ValueError('The expected Windows CUDA library is missing.')
    retry_locked(inspect)


def validate_spec(spec, name):
    u = urlsplit(spec['url'])
    if (spec['filename'] != name or u.scheme != 'https' or u.hostname not in OFFICIAL_HOSTS
            or unquote(u.path.rsplit('/', 1)[-1]) != name or not re.fullmatch(r'[0-9a-f]{64}', spec['sha256'])):
        raise ValueError('Invalid cached official wheel metadata.')
    return spec


def fetch_spec(curl, name):
    result = subprocess.run([curl, '--fail', '--location', '--silent', '--show-error',
                             '--proto', '=https', '--proto-redir', '=https', '--connect-timeout', '30',
                             '--max-time', '60', '--retry', '2', INDEX],
                            check=True, stdout=subprocess.PIPE, text=True, encoding='utf-8')
    return parse_spec(result.stdout, name)


def write_spec(sidecar, spec, size):
    # Sidecar is generated only after the downloaded wheel passes its hash check.
    with sidecar.open('w', encoding='utf-8') as file:
        json.dump({**spec, 'bytes': size}, file, indent=2)
        file.write('\n')


def download_wheel(directory):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    name = wheel_name()
    path = directory / name
    sidecar = path.with_suffix('.whl.verified.json')
    part = path.with_suffix('.whl.part')
    curl = shutil.which('curl.exe') or shutil.which('curl')

    if path.is_file() and sidecar.is_file():
        spec = validate_spec(json.loads(sidecar.read_text(encoding='utf-8')), name)
    else:
        if not curl:
            raise RuntimeError('curl.exe is required for persistent download. Use -WheelPath if you downloaded the wheel manually.')
        spec = fetch_spec(curl, name)

    def check(path):
        print(f'Checking SHA-256: {path.name}', flush=True)
        if file_sha256(path) != spec['sha256']:
            return False
        verify_wheel(path, name=name)
        return True

    if path.is_file():
        if not check(path):
            raise ValueError(f'Existing wheel failed the official checksum. Preserve or rename it, then retry: {path}')
        write_spec(sidecar, spec, path.stat().st_size)
        print(f'Reusing verified CUDA wheel: {path}', flush=True)
        return path

    if not curl:
        raise RuntimeError('curl.exe is not available.')
    if not (part.is_file() and check(part)):
        for attempt in range(1, 4):
            print(f'Downloading CUDA wheel (attempt {attempt}/3; partial file is retained): {part}', flush=True)
            # curl resumes an existing partial instead of downloading the wheel from the start.
            result = subprocess.run([curl, '--fail', '--location', '--proto', '=https', '--proto-redir', '=https',
                                     '--connect-timeout', '30', '--speed-time', '120', '--speed-limit', '1024',
                                     '--continue-at', '-', '--output', str(part), spec['url']])
            if part.is_file() and check(part):
                break
            if result.returncode == 0 or result.returncode in (22, 33, 36):
                # An invalid completed file or unsupported/failed HTTP range must
                # not poison the next attempt. Preserve it instead of deleting it.
                if part.is_file():
                    preserved = part.with_name(part.name + f'.retry-{time.time_ns()}')
                    retry_locked(lambda: part.rename(preserved))
                    print(f'Preserved unsuccessful partial: {preserved}', flush=True)
            if attempt == 3:
                raise RuntimeError('CUDA wheel download did not pass its official checksum. Retry later; existing files were preserved.')
            time.sleep(5 * attempt)
        else:
            raise RuntimeError('CUDA wheel download failed.')

    # Windows rename does not overwrite another existing destination; the
    # directory contains only the selected wheel and its own download artifacts.
    retry_locked(lambda: part.rename(path))
    write_spec(sidecar, spec, path.stat().st_size)
    print(f'Verified CUDA wheel saved: {path}', flush=True)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--name-only', action='store_true')
    mode.add_argument('--wheel-dir', type=Path)
    mode.add_argument('--verify-local', type=Path)
    args = p.parse_args()
    if args.name_only:
        print(wheel_name())
    elif args.verify_local:
        if args.verify_local.name != wheel_name():
            raise ValueError(f'Expected {wheel_name()} for the selected interpreter.')
        verify_wheel(args.verify_local)
        print(f'Wheel metadata and CUDA DLL check passed: {args.verify_local}')
        print(f'SHA-256: {file_sha256(args.verify_local)} (compare to the official index if downloaded manually)')
    else:
        download_wheel(args.wheel_dir)


if __name__ == '__main__':
    main()

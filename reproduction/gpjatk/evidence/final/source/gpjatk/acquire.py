"""Download official GPJATK on OSCAR, verify published MD5 and inventory 7z."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SIZE = 6053707231
MD5 = 'b89f49365862910be9cc64175420c020'
URL = 'https://zenodo.org/api/records/15130800/files/GPJATK.7z/content'


class RemoteArchive(io.RawIOBase):
    """Read only the 7z directory through bounded HTTP range requests."""
    def __init__(self):
        super().__init__()
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else SIZE + offset
        return self.position

    def read(self, length=-1):
        if length < 0 or length > 4 * 1024 * 1024:
            raise ValueError('Remote directory probe exceeded bounded read.')
        length = min(length, SIZE - self.position)
        if length <= 0:
            return b''
        request = urllib.request.Request(URL, headers={'Range': f'bytes={self.position}-{self.position+length-1}'})
        with urllib.request.urlopen(request, timeout=40) as src:
            if src.status != 206:
                raise ValueError('Directory probe requires range support.')
            body = src.read(length)
        if len(body) != length:
            raise ValueError('Short range read.')
        self.position += length
        return body


def parallel_download(root, partial):
    directory = root / 'download-parts'
    directory.mkdir(exist_ok=True)
    layout_path = directory / 'layout.json'
    if layout_path.exists():
        layout = json.loads(layout_path.read_text())
    else:
        prefix = partial.stat().st_size if partial.exists() else 0
        if prefix > SIZE:
            raise ValueError('Partial file is too large.')
        width = (SIZE - prefix + 7) // 8
        layout = {'prefix': prefix, 'ranges': [[a, min(a + width, SIZE) - 1]
                  for a in range(prefix, SIZE, width)] if width else []}
        layout_path.write_text(json.dumps(layout))
    def fetch(item):
        index, (start, end) = item
        path = directory / f'{index:02d}.part'
        offset = path.stat().st_size if path.exists() else 0
        total = end - start + 1
        if offset > total:
            raise ValueError('Part exceeds expected range.')
        if offset == total:
            return
        request = urllib.request.Request(URL, headers={'Range': f'bytes={start+offset}-{end}'})
        for attempt in range(4):
            try:
                offset = path.stat().st_size if path.exists() else 0
                request = urllib.request.Request(URL, headers={'Range': f'bytes={start+offset}-{end}'})
                with urllib.request.urlopen(request, timeout=90) as src:
                    expected = f'bytes {start+offset}-{end}/{SIZE}'
                    if src.status != 206 or src.headers.get('Content-Range') != expected:
                        raise ValueError('Unexpected HTTP range response.')
                    with path.open('ab') as dst:
                        while block := src.read(2 * 1024 * 1024):
                            dst.write(block)
                            if dst.tell() > total:
                                raise ValueError('Oversized range response.')
                if path.stat().st_size != total:
                    raise ValueError('Incomplete range response.')
                print(f'Completed download range {index+1}/{len(layout["ranges"])}', flush=True)
                return
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, enumerate(layout['ranges'])))
    import shutil
    with partial.open('r+b' if partial.exists() else 'wb') as dst:
        dst.seek(layout['prefix'])
        for index in range(len(layout['ranges'])):
            with (directory / f'{index:02d}.part').open('rb') as src:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
    if partial.stat().st_size != SIZE:
        raise ValueError('Reassembled archive has incorrect size.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not str(args.work.resolve()).startswith('/oscar/'):
        raise RuntimeError('Use an OSCAR Slurm compute allocation.')
    root = args.work / 'gpjatk'
    root.mkdir(parents=True, exist_ok=True)
    archive = root / 'GPJATK.7z'
    import py7zr
    if not (root / 'archive-members.remote.json').exists():
        try:
            with py7zr.SevenZipFile(RemoteArchive(), mode='r') as remote:
                names = remote.getnames()
            (root / 'archive-members.remote.json').write_text(json.dumps(names, indent=2) + '\n')
            print(f'Retrieved archive directory: {len(names)} members.', flush=True)
        except Exception as error:
            print(f'Directory probe unavailable ({type(error).__name__}); continuing full download.', flush=True)
    if not archive.exists():
        partial = root / 'GPJATK.7z.partial'
        parallel_download(root, partial)
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > SIZE:
            raise ValueError('Partial file is larger than expected archive.')
        if offset < SIZE:
            request = urllib.request.Request(URL, headers={'Range': f'bytes={offset}-'})
            with urllib.request.urlopen(request, timeout=90) as src:
                if src.status == 206:
                    value = src.headers.get('Content-Range', '')
                    if not value.startswith(f'bytes {offset}-') or not value.endswith(f'/{SIZE}'):
                        raise ValueError(f'Unexpected range: {value}')
                elif src.status == 200 and offset == 0:
                    pass
                else:
                    raise ValueError('Server did not honor resumable download.')
                started, last = time.monotonic(), time.monotonic()
                with partial.open('ab') as dst:
                    while block := src.read(8 * 1024 * 1024):
                        dst.write(block)
                        if dst.tell() > SIZE:
                            raise ValueError('Download exceeded expected size.')
                        if time.monotonic() - last >= 15:
                            elapsed = time.monotonic() - started
                            print(f'Downloaded {dst.tell()}/{SIZE} bytes; {(dst.tell()-offset)/elapsed/1e6:.1f} MB/s', flush=True)
                            last = time.monotonic()
        if partial.stat().st_size != SIZE:
            raise ValueError('Incomplete archive.')
        partial.replace(archive)
    md5, sha = hashlib.md5(), hashlib.sha256()
    with archive.open('rb') as stream:
        while block := stream.read(8 * 1024 * 1024):
            md5.update(block)
            sha.update(block)
    if archive.stat().st_size != SIZE or md5.hexdigest() != MD5:
        raise ValueError('Official archive size/MD5 check failed.')
    with py7zr.SevenZipFile(archive, mode='r') as packed:
        names = packed.getnames()
        for name in names:
            parts = PurePosixPath(name.replace('\\', '/'))
            if parts.is_absolute() or '..' in parts.parts:
                raise ValueError(f'Unsafe archive member: {name}')
        (root / 'archive-members.json').write_text(json.dumps(names, indent=2) + '\n')
        text = [n for n in names if n.lower().endswith(('.txt', '.pdf', '.xml'))]
        print('Archive verified. Extracting documentation and calibration only.', flush=True)
        packed.extract(path=root / 'raw', targets=text)
    report = {'source': 'https://zenodo.org/records/15130800', 'download_url': URL,
              'bytes': SIZE, 'published_md5': MD5, 'observed_md5': md5.hexdigest(),
              'sha256': sha.hexdigest(), 'member_count': len(names),
              'documentation_members': text, 'host': os.uname().nodename,
              'slurm_job_id': os.environ['SLURM_JOB_ID'], 'verified': True}
    (root / 'source.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()

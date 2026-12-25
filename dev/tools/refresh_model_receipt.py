"""Rebind Splash's native model receipt after a macOS device renumbering.

The launcher pins the original offline receipt. Only st_dev may change, and
only a full offline content verification can publish the new receipt. Splash
still consumes the native receipt format and performs all its normal checks.
"""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def owned_file(fd, mode):
    info = os.fstat(fd)
    return (stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == mode
            and info.st_uid == os.geteuid() and info.st_nlink == 1)


def read_receipt(path, mode):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        if not owned_file(fd, mode):
            raise ValueError(f'unsafe receipt: {path.name}')
        raw = stream.read(65537)
        if len(raw) > 65536:
            raise ValueError(f'oversize receipt: {path.name}')
        return raw


def observed_receipt(root, frozen, baseline):
    model = (root / 'model.json').read_bytes()
    if digest(model) != root.name:
        raise ValueError('the model record has changed')
    entries = json.loads(model)['files']
    original = frozen['files']
    if not original or entries.keys() != original.keys():
        raise ValueError('unexpected model inventory')
    updated = {}
    for name, expected in original.items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or relative.as_posix() != name:
            raise ValueError('invalid component name')
        blob = root.parents[2] / 'blobs' / relative
        link = root / relative
        entry = entries[name]
        if (entry['path'] != str(blob) or entry['digest'] != expected['digest']
                or not link.is_symlink() or str(link.readlink()) != str(blob)
                or link.resolve(strict=True) != blob):
            raise ValueError(f'model link or pin changed: {name}')
        info = blob.lstat()
        if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o400
                or info.st_uid != os.geteuid() or info.st_nlink != 1):
            raise ValueError(f'model component ownership or mode changed: {name}')
        identity = dict(ino=info.st_ino, size=info.st_size,
                        ctime_ns=info.st_ctime_ns, mtime_ns=info.st_mtime_ns)
        for field, value in identity.items():
            if expected[field] != value:
                raise ValueError(f'model component {field} changed: {name}')
        updated[name] = expected | {'dev': info.st_dev}
    if updated == original:
        return baseline
    return (json.dumps(frozen | {'files': updated}, sort_keys=True, indent=2) + '\n').encode()


def publish(path, raw):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.verified-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
            directory = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)


def refresh(root, baseline_pin, verify):
    if not root.is_absolute() or root.resolve(strict=True) != root or root.parent.name != '.resolved':
        raise ValueError('invalid model root')
    package = root.parents[2]
    fd = os.open(package / '.verified-refresh.lock',
                 os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, 'rb+'):
        if not owned_file(fd, 0o600):
            raise ValueError('unsafe receipt lock')
        fcntl.flock(fd, fcntl.LOCK_EX)
        baseline = read_receipt(package / 'verified.baseline.json', 0o400)
        if digest(baseline) != baseline_pin:
            raise ValueError('offline verification baseline pin mismatch')
        frozen = json.loads(baseline)
        if frozen['root'] != str(root) or frozen['model_json_sha256'] != root.name:
            raise ValueError('offline verification baseline is for a different model')
        expected = observed_receipt(root, frozen, baseline)
        active = package / 'verified.json'
        try:
            current = read_receipt(active, 0o600)
        except FileNotFoundError:
            current = None
        if current != expected:
            verify(root, full=True)
            if observed_receipt(root, frozen, baseline) != expected:
                raise ValueError('model component identity changed during verification')
            publish(active, expected)
        return digest(expected)


def main(runtime, root, baseline_pin):
    sys.path.insert(0, runtime)

    def verify(assembly_root, *, full):
        from install import assembly

        record = assembly.verify(assembly_root, full=full)
        size = sum(entry['bytes'] for entry in record['files'].values())
        print(f'Splash model receipt: fully verified {size} bytes across '
              f'{len(record["files"])} components', file=sys.stderr, flush=True)

    print(refresh(Path(root), baseline_pin, verify))


if __name__ == '__main__':
    main(*sys.argv[1:])

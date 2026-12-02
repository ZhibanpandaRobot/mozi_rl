"""Load mjlab without executing unrelated installed robot task plugins."""
def load_mjlab():
    import importlib.metadata as metadata
    original=metadata.entry_points
    def local_entries(**kwargs):
        result=original(**kwargs)
        return metadata.EntryPoints(ep for ep in result if ep.group != 'mjlab.tasks')
    metadata.entry_points=local_entries
    try:
        import mjlab
        return mjlab
    finally:
        metadata.entry_points=original


def wait_for_gpu(min_free_gb, timeout_s, on_wait):
    """Wait for memory on the selected CUDA device, without stopping other jobs."""
    if min_free_gb <= 0:
        return
    import time
    import torch
    deadline = time.monotonic() + timeout_s
    required = min_free_gb * 1024**3
    while True:
        free, total = torch.cuda.mem_get_info()
        if required > total:
            raise ValueError('Requested free GPU memory exceeds device capacity')
        if free >= required:
            return
        on_wait(free / 1024**3)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Timed out waiting for free GPU memory')
        time.sleep(min(30., remaining))


def snapshot_sources(destination):
    """Snapshot code with relative package paths, excluding historical runs/caches."""
    import hashlib
    from pathlib import Path
    import shutil
    root = Path(__file__).resolve().parents[1]
    destination = Path(destination)
    files = list(root.glob('*.py')) + list(root.glob('*.sh'))
    for package in ('core', 'scripts', 'tasks'):
        files += list((root / package).rglob('*.py')) + list((root / package).rglob('*.sh'))
    from .sts3215 import JSON
    files.append(JSON)
    hashes = {}
    for source in sorted(files):
        relative = source.relative_to(root.parent)
        if 'tests' in relative.parts:
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[relative.as_posix()] = hashlib.sha256(target.read_bytes()).hexdigest()
    return hashes

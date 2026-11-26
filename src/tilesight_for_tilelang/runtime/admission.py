"""Serialize cooperating collectors and acquire CUDA in the measured process."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import uuid


class AdmissionTimeout(RuntimeError):
    pass


def initialize_cuda(torch, status_path=None):
    """No test kernel; the same context survives through warmup and profiling."""
    def status(state, **facts):
        if status_path:
            path = Path(status_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(dict(status=state, phase='cuda_initialization',
                token=os.environ.get('TILESIGHT_ADMISSION_TOKEN'), **facts)), encoding='utf-8')
    try:
        probe = torch.empty(1, dtype=torch.uint8, device='cuda')
        torch.cuda.synchronize()
        del probe
        torch.cuda.empty_cache()
    except RuntimeError as error:
        # Only this pre-launch failure can authorize a fresh-process retry.
        message = str(error)
        unavailable = 'busy or unavailable' in message or 'cudaErrorDevicesUnavailable' in message
        status('busy' if unavailable else 'failed', error=message)
        raise
    status('ready')


@contextmanager
def gpu_lock(device_uuid, deadline, poll_seconds):
    """Host-local advisory lock; external CUDA clients need not obey it."""
    root = Path(tempfile.gettempdir()) / ('tilesight-ncu-' + str(getattr(os, 'getuid', lambda: 'user')()))
    root.mkdir(mode=0o700, exist_ok=True)
    path = root / (hashlib.sha256(device_uuid.encode()).hexdigest() + '.lock')
    with path.open('a+b') as stream:
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        acquired = False
        try:
            while not acquired:
                try:
                    if os.name == 'posix':
                        import fcntl
                        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    else:
                        import msvcrt
                        stream.seek(0)
                        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    acquired = True
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise AdmissionTimeout('GPU collection lock wait expired')
                    time.sleep(min(poll_seconds, max(0, deadline-time.monotonic())))
                except OSError as error:
                    import errno
                    if os.name == 'posix' or error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    if time.monotonic() >= deadline:
                        raise AdmissionTimeout('GPU collection lock wait expired')
                    time.sleep(min(poll_seconds, max(0, deadline-time.monotonic())))
            yield
        finally:
            if acquired:
                if os.name == 'posix':
                    import fcntl
                    fcntl.flock(stream, fcntl.LOCK_UN)
                else:
                    import msvcrt
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def collect(run, argv, *, request, directory, env, timeout, provenance):
    """Retry only a current attempt's explicit pre-launch busy receipt."""
    policy = request['gpu_admission']
    start = time.monotonic()
    deadline = start + policy['wait_seconds']
    status_path = Path(policy['status_path'])
    attempts = []
    info = provenance['gpu_admission'] = dict(attempts=attempts, wait_seconds=policy['wait_seconds'])
    try:
        with gpu_lock(request['device']['uuid'], deadline, policy['poll_seconds']):
            info['lock_wait_seconds'] = time.monotonic()-start
            while True:
                number = len(attempts)+1
                dest = directory / ('attempt-%03d' % number)
                dest.mkdir()
                command = list(argv)
                command[command.index('--export')+1] = str(dest / 'capture')
                token = uuid.uuid4().hex
                status_path.unlink(missing_ok=True)
                begin = time.monotonic()
                result = run(command, env=dict(env, TILESIGHT_ADMISSION_TOKEN=token), timeout=timeout)
                (dest / 'capture.stdout').write_text(result.stdout, encoding='utf-8')
                (dest / 'capture.stderr').write_text(result.stderr, encoding='utf-8')
                state = json.loads(status_path.read_text()) if status_path.exists() else {}
                if state:
                    (dest / 'admission.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
                attempts.append(dict(number=number, exit_code=result.returncode, seconds=time.monotonic()-begin,
                                     admission=state, artifact_directory=str(dest)))
                retry = (result.returncode != 0 and state.get('token') == token and
                         state.get('phase') == 'cuda_initialization' and state.get('status') == 'busy')
                if not retry:
                    info['status'] = 'collected' if result.returncode == 0 else 'failed'
                    return result, dest / 'capture.ncu-rep', command
                if time.monotonic() >= deadline:
                    raise AdmissionTimeout('GPU remained unavailable during initialization; retry deadline expired')
                time.sleep(min(policy['poll_seconds'], max(0, deadline-time.monotonic())))
    except AdmissionTimeout:
        info['status'] = 'timeout'
        raise
    finally:
        info['elapsed_seconds'] = time.monotonic()-start

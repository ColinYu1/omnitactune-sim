"""The flow generator and pi0.5 need other Python versions than Isaac Gym, so each runs in its own process. Messages are pickled and
go through stdin and stdout, with their length in front."""
import atexit
import os
import pickle
import struct
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _read(stream):
    head = stream.read(8)
    return pickle.loads(stream.read(struct.unpack('q', head)[0])) if len(head) == 8 else None


def _write(stream, x):
    data = pickle.dumps(x, 4)
    stream.write(struct.pack('q', len(data)) + data)
    stream.flush()


def serve(load):
    """Server side: answers every request (a tuple) with load()(*request). Everything printed goes to stderr."""
    out = os.fdopen(os.dup(1), 'wb')
    os.dup2(2, 1)
    f = load()
    _write(out, 'ready')
    while True:
        request = _read(sys.stdin.buffer)
        if request is None:
            return
        _write(out, f(*request))


class Remote:
    def __init__(self, python_variable, script, *args, **env):
        python = os.environ.get(python_variable)
        assert python, f'set {python_variable} to the Python interpreter of that environment, see omnitactune/charger/README.md'
        keep = {k: v for k, v in os.environ.items() if k not in ('LD_LIBRARY_PATH', 'PYTHONPATH')}
        keep['PATH'] = os.path.dirname(python) + ':/usr/bin:/bin'
        self.process = subprocess.Popen([python, f'{ROOT}/{script}', *map(str, args)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        env=dict(keep, **env), cwd=ROOT)
        atexit.register(self.process.kill)
        assert self._receive() == 'ready'

    def _receive(self):
        x = _read(self.process.stdout)
        assert x is not None, 'the other process has died, its error is printed above'
        return x

    def ask(self, *request):
        _write(self.process.stdin, request)
        return self._receive()


class Generator(Remote):
    def __init__(self, lora, steps=15):
        super().__init__('IM2FLOW2ACT_PYTHON', 'scripts/charger/generator_server.py', os.path.abspath(lora), steps)

    def __call__(self, images, points, seed, batch=10):
        """uint8 images (B, H, W, 3), first points (B, 1024, 2) in [0, 1] -> tracks (B, 32, 1024, 2)."""
        points = np.asarray(points, np.float32)
        return np.concatenate([self.ask(images[i:i + batch], points[i:i + batch], seed * 10 + i // batch) for i in range(0, len(images), batch)])


class Pi05(Remote):
    def __init__(self, checkpoint, memory=.65):
        super().__init__('OPENPI_PYTHON', 'omnitactune/charger/pi05/server.py', os.path.abspath(checkpoint),
                         XLA_PYTHON_CLIENT_MEM_FRACTION=str(memory), TF_CPP_MIN_LOG_LEVEL='2')

    def __call__(self, images, proprio):
        """-> (B, 10, 4)"""
        front, wrist = (images[c].permute(0, 2, 3, 1)[..., :3].cpu().numpy() for c in ('front', 'wrist'))
        return self.ask(front, wrist, proprio.cpu().numpy())

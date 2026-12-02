"""Passive GUI with deterministic shutdown (Linux/Windows).

MuJoCo's public launch_passive starts a daemon thread and Handle.close only
requests exit. At process exit, glfw.terminate can race render_loop/destroy.
Own that thread and join it BEFORE interpreter/GLFW teardown instead.

The private API dependency is intentionally confined here. Its signature is
checked at startup; tested with MuJoCo 3.10.0 and 3.17.0. Never fall back to the
unsafe daemon launcher. macOS needs mjpython's different main-thread UI model.
No GUI imports occur until launch_passive is called (headless stays headless).
"""
import inspect
import sys
import threading


class PassiveViewer:
    """Delegate the MuJoCo Handle API, but make close/context exit blocking."""

    def __init__(self, launch, model, data):
        self._handle = None
        self._error = None
        self._closing = False
        self._lock = threading.Lock()
        self._ready = threading.Event()
        # Keep model/data alive until the native viewer is completely destroyed.
        self._model, self._data = model, data
        self._thread = threading.Thread(
            target=self._run, args=(launch,), name='mozi-mujoco-viewer',
            daemon=False,
        )
        self._thread.start()
        try:
            self._ready.wait()
            if self._error is not None:
                raise RuntimeError('MuJoCo viewer startup failed') from self._error
            if self._handle is None:
                raise RuntimeError('MuJoCo viewer exited before returning a handle')
        except BaseException:
            self.close()
            raise

    def put_nowait(self, handle):
        """Queue-compatible callback used by MuJoCo's passive loader thread."""
        with self._lock:
            self._handle = handle
            # Also handle Ctrl+C while startup is still loading the model.
            if self._closing:
                handle.close()
        self._ready.set()

    def _run(self, launch):
        try:
            launch(self._model, self._data, run_physics_thread=False,
                   handle_return=self)
        except BaseException as error:
            self._error = error
        finally:
            self._ready.set()  # Startup failure must not leave caller waiting.

    def __getattr__(self, name):
        return getattr(self._handle, name)

    def close(self):
        """Request exit and wait through render_loop, loader join and destroy."""
        if threading.current_thread() is self._thread:
            raise RuntimeError('Close the viewer from the playback thread')
        with self._lock:
            if not self._closing:
                self._closing = True
                if self._handle is not None:
                    self._handle.close()
        # is_running() becoming False is NOT a teardown completion barrier.
        self._thread.join()
        if self._error is not None:
            raise RuntimeError('MuJoCo viewer thread failed') from self._error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def launch_passive(model, data):
    """Launch an owned passive viewer; caller MUST close it or use `with`."""
    if sys.platform == 'darwin':
        raise RuntimeError('Mozi managed viewer currently supports Linux/Windows, not macOS/mjpython')
    import mujoco
    from mujoco import viewer

    if not isinstance(model, mujoco.MjModel) or not isinstance(data, mujoco.MjData):
        raise TypeError('Expected a MuJoCo MjModel and MjData')
    launch = getattr(viewer, '_launch_internal', None)
    try:
        inspect.signature(launch).bind(model, data, run_physics_thread=False,
                                       handle_return=None)
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            f'Unsupported MuJoCo viewer API ({mujoco.__version__}); '
            'validated versions: 3.10.0, 3.17.0'
        ) from error
    mujoco.mj_forward(model, data)
    return PassiveViewer(launch, model, data)

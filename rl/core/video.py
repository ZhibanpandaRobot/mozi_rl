"""Streaming video via system ffmpeg; no imageio dependency in robot venv."""
from pathlib import Path
import shutil
import subprocess
import numpy as np

class VideoWriter:
    def __init__(self,path,fps=25):
        self.path=Path(path);self.fps=fps;self.process=None
        if self.path.exists():raise FileExistsError(self.path)
        if not shutil.which('ffmpeg'):raise RuntimeError('Install ffmpeg, or omit --video')
        self.path.parent.mkdir(parents=True,exist_ok=True)
    def append_data(self,frame):
        frame=np.asarray(frame,dtype=np.uint8)
        if frame.ndim!=3 or frame.shape[2]!=3:raise ValueError('Expected RGB video frame')
        if self.process is None:
            h,w=frame.shape[:2]
            self.process=subprocess.Popen(['ffmpeg','-nostdin','-n','-loglevel','error',
                '-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}',
                '-r',str(self.fps),'-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p',str(self.path)],
                stdin=subprocess.PIPE,stderr=subprocess.PIPE)
        self.process.stdin.write(np.ascontiguousarray(frame).tobytes())
    def close(self):
        if self.process is not None:
            self.process.stdin.close();error=self.process.stderr.read().decode()
            code=self.process.wait();self.process=None
            if code:raise RuntimeError(f'ffmpeg failed: {error}')

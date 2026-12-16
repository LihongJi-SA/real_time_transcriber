"""Persistent line-oriented wrappers around the Moses perl scripts.

Spawning a `perl` process costs ~140 ms on macOS, so running the 5-stage
pre/post-processing pipeline per sentence spends most of its time in process
startup. This keeps one long-lived worker per stage instead: same scripts,
same arguments, same output, but the startup cost (and truecase model loading)
is paid once per process.

The launcher wrapper sets ``$| = 1`` (flush stdout after every line) and sets
``$0`` so ``FindBin`` inside tokenizer.perl resolves its prefix files correctly.
"""
import atexit
import subprocess
import weakref
from pathlib import Path

_PERL_LAUNCHER = "$|=1; $0 = shift @ARGV; do $0; die $@ if $@;"

_PIPELINES = weakref.WeakSet()


@atexit.register
def _close_all_pipelines():
    for pipeline in list(_PIPELINES):
        pipeline.close()


class PersistentPipeline:
    """A chain of line-by-line text filters running as persistent subprocesses."""

    def __init__(self, stages):
        self._stages = [self._spawn(stage) for stage in stages]
        _PIPELINES.add(self)

    @staticmethod
    def _spawn(args):
        cmd = ["perl", "-e", _PERL_LAUNCHER, "--", *(str(arg) for arg in args)]
        return subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

    def run(self, text):
        if not text:
            return ""
        for process in self._stages:
            lines = text.splitlines()
            if not lines:
                return ""
            try:
                process.stdin.write("".join(line + "\n" for line in lines))
                process.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                raise RuntimeError(f"Moses pipeline worker exited unexpectedly: {process.args}") from exc
            outputs = [process.stdout.readline() for _ in lines]
            if any(line == "" for line in outputs):
                raise RuntimeError(f"Moses pipeline worker returned EOF: {process.args}")
            text = "".join(outputs)
        return text

    def close(self):
        _PIPELINES.discard(self)
        stages = getattr(self, "_stages", None)
        if stages is None:
            return
        self._stages = []
        for process in stages:
            if process.poll() is None:
                try:
                    process.stdin.close()
                except Exception:
                    pass
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill()
            try:
                process.stdout.close()
            except Exception:
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

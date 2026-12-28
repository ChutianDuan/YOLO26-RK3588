"""No NPU work. Use temporary directories and children that only inspect descriptors."""
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

from edgevision import experiments as lab, locking, models


class NativeLock(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.native = self.root / "yolo_run"
        self.native.mkdir()
        mock_root = patch.object(locking, "ROOT", self.root)
        mock_root.start()
        self.addCleanup(mock_root.stop)

    def test_child_keeps_lock_across_launchers_and_results(self) -> None:
        # Close the launcher's fd while a real child is still alive. Neither
        # another --runs directory nor a model query may open the hardware.
        job = {"directory": str(self.root / "second"), "command": ["/usr/bin/true"], "timeout_seconds": 5}
        with locking.native_lock() as fd:
            reader = subprocess.Popen(["/usr/bin/cat"], stdin=subprocess.PIPE, pass_fds=(fd,))
        with reader, locking.result_lock(self.root / "first"), locking.result_lock(self.root / "second"):
            with self.assertRaisesRegex(RuntimeError, "another native task"):
                lab._monitor(job, threading.Event())
            self.assertFalse((self.root / "second/native.log").exists())
            with patch.object(models, "list_models", side_effect=AssertionError("unexpected model access")):
                with self.assertRaisesRegex(RuntimeError, "another native task"):
                    models.probe_models(self.root / "unused")
            reader.communicate(timeout=5)
        self.assertEqual(lab._monitor(job, threading.Event()), ("completed", 0))

    def test_monitor_passes_the_checkout_lease_to_exec(self) -> None:
        code = ("import os, sys\n"
                "for fd in os.listdir('/proc/self/fd'):\n"
                "    try:\n"
                "        if os.path.samefile('/proc/self/fd/'+fd, sys.argv[1]): sys.exit(0)\n"
                "    except FileNotFoundError: pass\n"
                "sys.exit(1)\n")
        job = {"directory": str(self.root), "timeout_seconds": 5,
               "command": ["/usr/bin/python3", "-I", "-c", code, str(self.native)]}
        self.assertEqual(lab._monitor(job, threading.Event()), ("completed", 0))
        with locking.native_lock():
            pass

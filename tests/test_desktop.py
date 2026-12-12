import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import jobs
from hub import Window, recording


class DesktopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def wait_for(self, condition):
        deadline = time.monotonic() + 40
        while not condition():
            QTest.qWait(50)
            self.assertLess(time.monotonic(), deadline, [list(j.lines) for j in jobs.JOBS])

    def test_training_live_and_replay(self):
        with (
            tempfile.TemporaryDirectory(dir=jobs.ROOT) as folder,
            patch.object(jobs, "RUNS_DIR", Path(folder) / "runs"),
            patch.object(jobs, "REPLAY_DIR", Path(folder) / "replays"),
            patch.object(jobs, "JOBS", []),
        ):
            window = Window()
            try:
                window.show()
                window.preset.setCurrentIndex(3)
                window.preset_changed(3)
                self.assertEqual(window.envs.value(), 8192)
                self.assertEqual(window.network.currentText(), "Shallow")
                window.name.setText("smoke")
                window.envs.setValue(2)
                window.steps.setValue(8)
                window.iterations.setValue(1)
                window.physics.setCurrentText("massless")
                window.hardware.setCurrentText("cpu")
                window.compile_off.setChecked(True)
                window.train_button.click()
                self.wait_for(lambda: window.view.frame is not None and window.checkpoint.count())
                self.assertEqual(window.meta["iter"], 0)
                self.assertEqual(window.checkpoint.currentData().parent.name, "smoke")
                for i in range(window.camera.count()):
                    window.camera.setCurrentIndex(i)
                    self.assertFalse(window.view.grab().isNull())
                window.count.setValue(2)
                window.seconds.setValue(1)
                window.record_button.click()
                self.wait_for(lambda: window.replay is not None)
                self.assertIsNone(window.process)
                self.assertEqual(window.bird.count(), 2)
                window.bird.setCurrentIndex(1)
                window.play.click()
                window.seek.setValue(10)
                self.assertEqual(window.position, 10)
                window.resume_button.click()
                self.assertFalse(window.physics.isEnabled())
                self.assertFalse(window.network.isEnabled())
                self.assertEqual(window.network.currentText(), "Shallow")
                self.assertEqual(window.resume_path.name, "latest.pt")
                self.assertTrue(all(j.status == "done" for j in jobs.JOBS))
            finally:
                window.close()
                self.wait_for(lambda: all(j.proc.poll() is not None for j in jobs.JOBS))

    def test_legacy_replay_data(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.html"
            path.write_text('<script>const DATA = {"birds":[{"frames":[[1]],"rings":[{}]}]};</script>')
            self.assertEqual(recording(path)["birds"][0]["frames"], [[1]])

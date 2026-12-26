"""Offline tests for channel isolation, archive identity, and stale artifact rejection."""
from pathlib import Path
import json
import tempfile
import unittest

from publish_docs import stage


class PublishDocsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.pages = self.root / "pages"
        self.pages.mkdir()
        (self.pages / ".git").mkdir()
        for name in ("en", "ko"):
            (self.pages / name).mkdir()
            (self.pages / name / "index.html").write_text(f"legacy {name}")
        (self.pages / "index.html").write_text("legacy stable")
        (self.pages / ".nojekyll").touch()

    def artifact(self, channel, revision, version="0.7.6", dirty=False):
        src = self.root / f"{channel}-{revision[:12]}"
        src.mkdir()
        for lang in ("en", "ko"):
            (src / lang).mkdir()
            (src / lang / "index.html").write_text(f"{channel} {revision} {lang}")
        (src / "index.html").write_text(f"{channel} {revision}")
        (src / ".nojekyll").touch()
        (src / "build-info.json").write_text(json.dumps(dict(
            channel=channel, revision=revision, version=version, dirty=dirty,
        )))
        return src

    def test_dev_isolation_and_replacement(self):
        first = self.artifact("dev", "a" * 40)
        stage(first, self.pages, "a" * 40, "dev")
        (self.pages / "dev" / "stale.html").touch()
        second = self.artifact("dev", "b" * 40)
        stage(second, self.pages, "b" * 40, "dev")
        self.assertFalse((self.pages / "dev" / "stale.html").exists())
        self.assertEqual((self.pages / "index.html").read_text(), "legacy stable")
        self.assertEqual((self.pages / "en/index.html").read_text(), "legacy en")
        self.assertEqual((self.pages / "ko/index.html").read_text(), "legacy ko")
        self.assertIn("b" * 40, (self.pages / "dev/index.html").read_text())

    def test_stable_archives_preserve_dev_and_old_revisions(self):
        dev = self.artifact("dev", "d" * 40)
        stage(dev, self.pages, "d" * 40, "dev")
        a = self.artifact("stable", "a" * 40)
        b = self.artifact("stable", "b" * 40)
        stage(a, self.pages, "a" * 40, "stable")
        archive = self.pages / "versions" / "0.7.6" / ("a" * 40)
        original = (archive / "index.html").read_bytes()
        stage(a, self.pages, "a" * 40, "stable")
        stage(b, self.pages, "b" * 40, "stable")
        self.assertEqual((archive / "index.html").read_bytes(), original)
        self.assertIn("b" * 40, (self.pages / "index.html").read_text())
        self.assertIn("d" * 40, (self.pages / "dev/index.html").read_text())
        self.assertIn("0.7.6/" + "a" * 40, (self.pages / "versions/index.html").read_text())
        self.assertIn("0.7.6/" + "b" * 40, (self.pages / "versions/index.html").read_text())

    def test_rejects_stale_dirty_or_wrong_channel(self):
        src = self.artifact("dev", "a" * 40)
        dirty = self.artifact("dev", "b" * 40, dirty=True)
        for artifact, revision, channel in ((src, "b" * 40, "dev"), (src, "a" * 40, "stable"),
                                             (dirty, "b" * 40, "dev")):
            with self.assertRaises(ValueError):
                stage(artifact, self.pages, revision, channel)
        self.assertFalse((self.pages / "dev").exists())


if __name__ == "__main__":
    unittest.main()

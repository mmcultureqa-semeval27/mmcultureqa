"""Exercise the downloader against a local copy of the Hub layout."""

import io
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from data import download_data


class DownloadTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.hub = Path(tmp.name) / "hub"
        self.root = Path(tmp.name) / "local"
        (self.hub / "archives").mkdir(parents=True)

    def rows(self, task, region, lang):
        path = self.hub / task / region / f"dev_{lang}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        row = {"id": "1", "image": "images/1.jpg"}
        if task == "sqa":
            row["audio"] = f"audio/{lang}/1.wav"
        pq.write_table(pa.Table.from_pylist([row]), path)

    def archive(self, name, member):
        with zipfile.ZipFile(self.hub / "archives" / name, "w") as zf:
            zf.writestr(member, b"media")

    def download(self, *args):
        def local_file(name, root):
            return self.hub / name

        with patch("sys.argv", ["download_data.py", "--root", str(self.root), *args]), \
                patch.object(download_data, "fetch", side_effect=local_file) as fetch, \
                redirect_stdout(io.StringIO()) as output:
            download_data.main()
        self.assertNotIn("FILES MISSING", output.getvalue())
        return [call.args[0] for call in fetch.call_args_list]

    def test_country_both_tasks(self):
        for task in ("qa", "sqa"):
            self.rows(task, "china", "zh")
        self.archive("images_china_zh_dev.zip", "images/1.jpg")
        self.archive("audio_china_zh_dev.zip", "audio/zh/1.wav")
        self.download("--region", "china", "--tracks", "zh")
        self.assertTrue((self.root / "rows/qa_china_dev_zh.parquet").is_file())
        self.assertTrue((self.root / "rows/sqa_china_dev_zh.parquet").is_file())
        self.assertTrue((self.root / "images/1.jpg").is_file())
        self.assertTrue((self.root / "audio/zh/1.wav").is_file())

    def test_default_region_shares_images_and_skips_audio_for_qa(self):
        for lang in ("en", "msa"):
            self.rows("qa", "mena", lang)
        self.archive("images_mena_dev.zip", "images/1.jpg")
        calls = self.download("--task", "qa", "--tracks", "en", "msa")
        self.assertEqual(calls.count("archives/images_mena_dev.zip"), 1)
        self.assertTrue((self.root / "images/1.jpg").is_file())

    def test_country_images_are_per_language(self):
        for lang in ("hi", "te"):
            self.rows("qa", "india", lang)
            self.archive(f"images_india_{lang}_dev.zip", "images/1.jpg")
        calls = self.download("--task", "qa", "--region", "india", "--tracks", "hi", "te")
        self.assertCountEqual([name for name in calls if name.endswith(".zip")],
                              ["archives/images_india_hi_dev.zip", "archives/images_india_te_dev.zip"])

    def test_rows_only_preserves_region_with_underscore(self):
        self.rows("qa", "sri_lanka", "si")
        self.download("--region", "sri_lanka", "--tracks", "si", "--task", "qa", "--no-media")
        self.assertTrue((self.root / "rows/qa_sri_lanka_dev_si.parquet").is_file())

    def test_rejects_unknown_track_before_download(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            self.download("--region", "china", "--tracks", "en")
        self.assertEqual(exc.exception.code, 2)
        self.assertFalse(self.root.exists())

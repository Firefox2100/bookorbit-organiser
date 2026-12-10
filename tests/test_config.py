from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bookorbit_organiser.config import ConfigurationError, load_dotenv


class DotenvTests(unittest.TestCase):
    def test_loads_values_without_overwriting_environment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("SYNTHETIC_ONE='one'\nSYNTHETIC_TWO=from-file\n", encoding="utf-8")
            with patch.dict(os.environ, {"SYNTHETIC_TWO": "already-set"}, clear=False):
                os.environ.pop("SYNTHETIC_ONE", None)
                load_dotenv(path)
                self.assertEqual(os.environ["SYNTHETIC_ONE"], "one")
                self.assertEqual(os.environ["SYNTHETIC_TWO"], "already-set")
                os.environ.pop("SYNTHETIC_ONE", None)

    def test_rejects_non_assignment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("not an assignment\n", encoding="utf-8")
            with self.assertRaises(ConfigurationError):
                load_dotenv(path)


if __name__ == "__main__":
    unittest.main()

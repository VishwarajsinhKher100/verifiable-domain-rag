import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class AppTests(unittest.TestCase):
    def test_app_starts_without_exceptions(self) -> None:
        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"),
            default_timeout=60,
        ).run()

        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs), 4)


if __name__ == "__main__":
    unittest.main()

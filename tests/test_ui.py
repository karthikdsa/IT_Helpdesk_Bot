import os
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src import ROOT


class Interface(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, OPENAI_API_KEY=""))
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)

    def test_preview(self):
        app = self.app.run()
        app.button[0].click().run()
        self.assertEqual(app.code[0].value, "vpn.md#0")
        original = app.session_state.active
        app.chat_input[0].set_value("What if it happens again?").run()
        self.assertEqual(len(app.chat_message), 4)
        next(b for b in app.button if b.label == "New chat").click().run()
        self.assertFalse(app.chat_message)
        app.chat_input[0].set_value("Check ticket IT-1001").run()
        self.assertEqual(
            app.session_state.chats[app.session_state.active][-1][1]["outcome"],
            "status",
        )
        app.chat_input[0].set_value("Error NW-999").run()
        self.assertTrue(app.get("download_button"))
        app.button(key=original).click().run()
        self.assertEqual(app.session_state.active, original)
        self.assertEqual(len(app.chat_message), 4)
        self.assertFalse(app.exception)

    def test_graph_session(self):
        with (
            patch.dict(os.environ, OPENAI_API_KEY="offline-test-placeholder"),
            patch("src.INDEX", ROOT / "app.py"),
            patch("src.graph.build_graph") as build,
            patch("src.graph.turn") as ask,
        ):
            ask.return_value = {
                "outcome": "status",
                "response": "Demo",
                "passed": [],
                "attempts": [],
            }
            app = self.app.run()
            for q in ("Check IT-1001", "What about IT-1002?"):
                app.chat_input[0].set_value(q).run()
                ask.assert_called_with(build.return_value, q, app.session_state.active)
            build.assert_called_once()
            self.assertFalse(app.exception)

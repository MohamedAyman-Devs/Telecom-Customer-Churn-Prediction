"""Exercise both ChurnIQ pages using Streamlit's headless app runner."""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class DashboardTest(unittest.TestCase):
    def test_dashboard_and_prediction(self):
        path = Path(__file__).resolve().parent / "app" / "app.py"
        app = AppTest.from_file(str(path), default_timeout=30).run()

        def check_page():
            self.assertFalse(app.exception, [e.value for e in app.exception])
            self.assertFalse(app.error, [e.value for e in app.error])

        check_page()
        self.assertEqual(len(app.get("plotly_chart")), 4)
        app.toggle[0].set_value(not app.toggle[0].value).run()
        check_page()
        app.radio[0].set_value(app.radio[0].options[1]).run()
        check_page()
        self.assertEqual(len(app.selectbox) + len(app.number_input), 19)
        app.button[0].click().run()
        check_page()
        self.assertTrue(any(
            'class="result-card ' in block.value and "churn risk" in block.value.lower()
            for block in app.markdown
        ))


if __name__ == "__main__":
    unittest.main()

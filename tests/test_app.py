"""
Smoke tests for the saved models and the Streamlit app (run before every deployment):
    python tests/test_app.py
Uses Streamlit's built-in AppTest, so no browser is needed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.predict import explain_booking, load_all_models, load_model, predict_bookings  # noqa: E402


def test_models():
    models, meta = load_all_models()
    assert set(models) == set(meta["models"]), "every model in the metadata must load"
    booking = dict(meta["defaults"])
    for key, m in models.items():
        out = predict_bookings(m, meta, [booking], key=key)
        p = out["cancel_probability"].iloc[0]
        assert 0.0 <= p <= 1.0
        print(f"  {meta['models'][key]['name']:<28} typical booking -> {p:.3f}")
    final, _ = load_model()
    final_p, _ = load_model(use_pickle=True)
    X = pd.DataFrame([booking] * 3)
    assert np.allclose(final.predict_proba(X[meta['input_columns']]), final_p.predict_proba(X[meta['input_columns']]))
    p, why = explain_booking(final, meta, {**booking, "lead_time": 300, "special_requests": 0})
    assert len(why) > 10 and why["effect"].abs().max() > 0
    risky = predict_bookings(final, meta, [{**booking, "lead_time": 300, "deposit_type": "Non Refund"}])
    safe = predict_bookings(final, meta, [{**booking, "lead_time": 2, "special_requests": 3, "parking_spaces": 1}])
    assert risky["cancel_probability"].iloc[0] > safe["cancel_probability"].iloc[0]
    print("  models OK")


def test_pages():
    from streamlit.testing.v1 import AppTest
    app_dir = ROOT / "app"
    pages = [app_dir / "Home.py"] + sorted((app_dir / "pages").glob("*.py"))
    for page in pages:
        at = AppTest.from_file(str(page), default_timeout=120).run()
        assert not at.exception, f"{page.name}: {at.exception}"
        if "Predict" in page.name:
            at.button[0].click().run()          # the form's "Predict cancellation risk" button
            assert not at.exception, f"{page.name} after predict: {at.exception}"
            assert any("Probability of cancellation" in m.label for m in at.metric)
        print(f"  page OK: {page.name}")


if __name__ == "__main__":
    test_models()
    test_pages()
    print("All smoke tests passed.")

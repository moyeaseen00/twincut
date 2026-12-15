"""End to end: the demo remake has five planted mistakes; compare must catch every one and pass the rest."""
from twincut import demo
from twincut.compare import compare


def test_demo_catches_planted_mistakes(tmp_path):
    ref, ours = demo.make(str(tmp_path))
    rep = compare(ref, ours, str(tmp_path / "report"), progress=lambda *a: None)
    status = {c["check"]: c["status"] for c in rep["checks"]}

    for name in ("Cuts", "Audio offset", "Look: saturation", "Look: sharpness", "Look: grain"):
        assert status[name] == "FAIL", (name, status)
    for name in ("Duration", "Loudness", "Look: brightness", "Look: contrast"):
        assert status[name] == "PASS", (name, status)

    assert 3.1 <= rep["extra_cuts"][0] <= 3.3                 # cut planted at 3.2 s
    worst = [w["time"] for w in rep["worst_moments"]]
    assert any(2.9 <= t <= 3.3 for t in worst)               # the drift curve points at the late cut
    for f in ("report.html", "report.json", "side_by_side.mp4"):
        assert (tmp_path / "report" / f).exists(), f

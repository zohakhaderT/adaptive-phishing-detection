import json
from integration.publish import publish_model, reset_active

def test_publish_then_reset(tmp_path):
    publish_model({"dummy": 1}, "v2", tmp_path)
    manifest = json.loads((tmp_path / "active.json").read_text())
    assert manifest["version"] == "v2"
    assert (tmp_path / manifest["path"]).is_file()
    reset_active(tmp_path)
    assert not (tmp_path / "active.json").exists()
    reset_active(tmp_path)   # safe to call twice
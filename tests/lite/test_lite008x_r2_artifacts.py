import pytest
from experiments.lite008x_r2_artifacts import publish, validate_complete, REQUIRED


def test_raw_cannot_be_overwritten(tmp_path):
    p=tmp_path/'raw.json';first=publish(p, {'raw':[1,2]})
    with pytest.raises(FileExistsError):publish(p, {'summary':2})
    assert p.read_text()=='{"raw":[1,2]}\n'
    assert (tmp_path/'raw.json.incomplete').exists()
    assert first['file_sha256']!=first['canonical_payload_sha256']


def test_required_raw_and_reload(tmp_path):
    raw=publish(tmp_path/'raw.json', {'x':1})
    unit={k:'bound' for k in REQUIRED};unit.update(completion_state='COMPLETED',output_inventory=[raw],raw_results=[raw])
    assert validate_complete(unit)
    (tmp_path/'raw.json').unlink()
    with pytest.raises(FileNotFoundError):validate_complete(unit)


def test_incomplete_rejected():
    with pytest.raises(ValueError):validate_complete({'completion_state':'INCOMPLETE'})

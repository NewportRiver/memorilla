import json
from pathlib import Path
import pytest
from experiments.lite_stage_b_r1_supervise import atomic_json, persist_receipt, settle_once


def make(tmp_path):
    ledger=tmp_path/'ledger.json'; tx=tmp_path/'tx.json'
    atomic_json(ledger, {'actual_seconds':10.0,'reserved_seconds':5.0,'work_units':[{'reservation_id':'r','attempt_id':'a','estimate':5.0,'status':'reserved'}],'settlements':{}})
    atomic_json(tx, {'attempt_id':'a','reservation_id':'r','state':'RUNNING','settled':False})
    return ledger,tx


def test_receipt_persisted_and_settled_once(tmp_path):
    ledger,tx=make(tmp_path)
    persist_receipt(tx, {'elapsed_seconds':3.5,'returncode':0,'rss_bytes':100,'cpu_seconds':2})
    settle_once(ledger,tx,elapsed=None,status='COMPLETED')
    first=json.loads(ledger.read_text())
    settle_once(ledger,tx,elapsed=None,status='COMPLETED')
    assert json.loads(ledger.read_text())==first
    assert first['actual_seconds']==13.5
    assert len(first['settlements'])==1


def test_missing_receipt_fails_closed(tmp_path):
    ledger,tx=make(tmp_path)
    with pytest.raises(RuntimeError): settle_once(ledger,tx,elapsed=None,status='COMPLETED')


def test_unknown_reservation_fails_closed(tmp_path):
    ledger,tx=make(tmp_path)
    persist_receipt(tx, {'elapsed_seconds':3.5,'returncode':0})
    d=json.loads(tx.read_text()); d['reservation_id']='unknown'; atomic_json(tx,d)
    with pytest.raises(RuntimeError): settle_once(ledger,tx,elapsed=None,status='COMPLETED')


def test_crash_after_ledger_publication_recovers_receipt(tmp_path):
    ledger,tx=make(tmp_path)
    persist_receipt(tx, {'elapsed_seconds':4.25,'returncode':1})
    settle_once(ledger,tx,elapsed=None,status='FAILED')
    assert json.loads(ledger.read_text())['actual_seconds']==14.25

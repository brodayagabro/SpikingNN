"""Progress observes finished work and leaves scientific outputs untouched."""
import io
import json
from pathlib import Path
import sys
import threading

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'topubsrc'))
from progress import ProgressBar, generation_progress


class Terminal(io.StringIO):
    def isatty(self):
        return True


@pytest.mark.parametrize('stream_type', [io.StringIO, Terminal])
def test_completed_and_resumed_counts(stream_type):
    stream = stream_type()
    with ProgressBar(81, 'sweep', initial=70, stream=stream) as bar:
        bar.update(71)
        bar.update(81)
    text = stream.getvalue()
    assert '70/81' in text and '81/81' in text and '100.0%' in text
    assert '(completed)' in text and text.endswith('\n')
    assert ('\r' in text) == (stream_type is Terminal)


def test_failure_does_not_report_false_completion():
    stream = io.StringIO()
    with pytest.raises(RuntimeError):
        with ProgressBar(81, 'sweep', stream=stream) as bar:
            bar.update(4)
            raise RuntimeError('Failed training')
    assert '4/81' in stream.getvalue() and '(stopped)' in stream.getvalue()
    assert '100.0%' not in stream.getvalue()


def test_generation_monitor_reads_progress_live_and_cleans_up(tmp_path, monkeypatch):
    path = tmp_path/'progress.json'
    stream = Terminal()
    monkeypatch.setattr(sys, 'stderr', stream)
    observed = threading.Event()
    original = ProgressBar.update

    def update(self, count, **kwargs):
        original(self, count, **kwargs)
        if count == 1:
            observed.set()

    monkeypatch.setattr(ProgressBar, 'update', update)
    with generation_progress(path, 3, 'generations'):
        path.write_text(json.dumps(dict(generation=1, generations=3)))
        assert observed.wait(3), 'Monitor did not read completed generation'
        print('validation checkpoint')
        path.write_text(json.dumps(dict(generation=3, generations=3)))
    assert '0/3' in stream.getvalue() and '3/3' in stream.getvalue()
    assert '(completed)' in stream.getvalue()
    assert not any(t.name == 'generation-progress' for t in threading.enumerate())
    assert list(tmp_path.iterdir()) == [path]


def test_generation_monitor_exception_and_final_read(tmp_path, capsys):
    path = tmp_path/'progress.json'
    with pytest.raises(RuntimeError):
        with generation_progress(path, 3, 'generations'):
            # Short operation: final read must work even before the first poll.
            path.write_text(json.dumps(dict(generation=1, generations=3)))
            raise RuntimeError('interrupted')
    text = capsys.readouterr().err
    assert '1/3' in text and '(stopped)' in text and '100.0%' not in text
    assert not any(t.name == 'generation-progress' for t in threading.enumerate())


def test_disabled_monitor_neither_polls_nor_prints(tmp_path, capsys):
    with generation_progress(tmp_path/'missing.json', 3, 'generations', enabled=False):
        assert not any(t.name == 'generation-progress' for t in threading.enumerate())
    with ProgressBar(81, 'sweep', enabled=False) as bar:
        bar.update(81)
    assert capsys.readouterr().err == ''
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('name', ['A_balance', 'B_balance'])
def test_no_progress_cli_does_not_enter_scientific_configuration(name, tmp_path, monkeypatch):
    import importlib
    exp = importlib.import_module(name+'.src.experiment')
    sweep = importlib.import_module(name+'.src.sweep')
    observed = []
    monkeypatch.setattr(exp, 'train', lambda spec, *a, **kw: observed.append((spec, kw)))
    args = ['train', '--stage', '1', '--output', str(tmp_path/'train'), '--no-progress']
    if name == 'B_balance':
        args += ['--parent', str(exp.ROOT/'genomes'/exp.GENOMES[0])]
    exp.main(args)
    assert observed[0][0] == exp.load_stage(1)
    assert observed[0][1]['progress'] is False
    assert 'progress.py' in exp.source_hashes()
    observed.clear()
    monkeypatch.setattr(sweep, 'sweep', lambda *a, **kw: observed.append(kw))
    sweep.main(['--stage', '1', '--output', str(tmp_path/'sweep'), '--no-progress'])
    assert observed == [dict(progress=False)]

"""Independent C3/C4/C5 grids from A and B, validation-only top-five selection.

No numerical model or GA changes. Inputs are copied into a self-contained study;
one global job pool schedules every branch fairly. Analyze never changes fitness.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

SOURCE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SOURCE))
from C_setpoint.src import experiment as exp
from evolution import write_csv
from genome import file_hash, load_solution as load_balance, write_json
from model import ANGLE_LIMIT, SETTLE_SPEED, simulate
from progress import ProgressBar

INPUTS = exp.ROOT / 'configs/parent_sweep'
BRANCHES = tuple(f'{parent}_C{stage}' for stage in (3, 4, 5) for parent in ('A', 'B'))


def utc():
    return datetime.now(timezone.utc).isoformat()


def transfer(source, configuration, output, restrict_muscle_weights=False):
    """Transfer A/B genes and append eight zero commands; weight restriction is opt-in.

    A's two muscle weights need a coordinate change to C's existing bounds.
    Out-of-domain values are rejected unless an explicit muscle-weight
    restriction is requested: only those two physical weights may be clipped.
    Adjacent floating-point coordinates may
    be needed to reproduce an original log-decoded physical value exactly.
    """
    old, unit = load_balance(source)
    target = exp.make_genome(configuration)
    if old.kind != 'none' or old.controller.data['experiment'] not in ('A_balance', 'B_balance'):
        raise ValueError('Expected a portable A/B balance controller')
    if old.controller.data['mechanics'] != target.controller.data['mechanics']:
        raise ValueError('Parent mechanics differ')
    if not np.array_equal(old.controller.free, target.controller.free):
        raise ValueError('Parent mutable coordinates differ')
    original = old.decode(unit)[0]
    physical = original.copy()
    if restrict_muscle_weights:
        for index in (16, 23):
            field = target.controller.data['parameters'][index]
            physical[index] = np.clip(physical[index], field['minimum'], field['maximum'])
    encoded = target.controller.encode(physical)
    converted = unit.copy()
    changed = []
    for j, index in enumerate(target.controller.free):
        a = old.controller.data['parameters'][index]
        b = target.controller.data['parameters'][index]
        if any(a[k] != b[k] for k in ('name', 'mutable')) or (a['scale'] != b['scale'] and not (restrict_muscle_weights and index in (16, 23))):
            raise ValueError(f'Unexpected parent coordinate change: {a["name"]}')
        if (a['minimum'], a['maximum'], a['scale']) == (b['minimum'], b['maximum'], b['scale']):
            continue
        if index not in (16, 23):
            raise ValueError(f'Unexpected parent domain change: {a["name"]}')
        left = right = float(encoded[j]); candidates = [left]
        for _ in range(64):
            left = np.nextafter(left, 0.); right = np.nextafter(right, 1.)
            candidates.extend((left, right))
        for candidate in candidates:
            converted[j] = candidate
            if target.controller.decode(converted)[index] == physical[index]:
                break
        else:
            raise ValueError(f'Cannot preserve physical value exactly: {a["name"]}')
        changed.append(a['name'])
    result = np.r_[converted, np.full(8, .5)]
    decoded, command = target.decode(result)
    if decoded.tobytes() != physical.tobytes() or np.any(command):
        raise AssertionError('Physical parent or zero cubic command changed')
    adjustments = {target.controller.data['parameters'][i]['name']: dict(before=float(original[i]), after=float(physical[i]))
                   for i in (16, 23) if original[i] != physical[i]}
    target.save(output, result, origin='A/B parent; explicit muscle-weight restriction' if restrict_muscle_weights else 'A/B parent; exact physical transfer; zero cubic commands',
                source_sha256=file_hash(source), changed_coordinate_fields=changed,
                physical_genes_byte_identical=not adjustments, physical_adjustments=adjustments,
                other_physical_genes_byte_identical=True)
    return dict(source_sha256=file_hash(source), parent_sha256=file_hash(output),
                physical_sha256=exp.array_hash(physical), changed_coordinate_fields=changed,
                physical_adjustments=adjustments)


def prepare(parent_a, parent_b, inputs=INPUTS, populations=range(10, 51, 5), generations=range(100, 1001, 50), muscle_weight_max=None):
    if muscle_weight_max is not None and (not np.isfinite(muscle_weight_max) or not 0 < muscle_weight_max < .1):
        raise ValueError('muscle_weight_max must be finite and in (0, 0.1)')
    def stage_spec(stage):
        spec = exp.load_stage(stage)
        if muscle_weight_max is not None:
            for index in (16, 23):
                field = spec['configuration']['parameters'][index]
                field.update(minimum=0., maximum=float(muscle_weight_max), scale='linear',
                             value=float(np.clip(field['value'], 0., muscle_weight_max)))
        return spec
    inputs = Path(inputs).resolve(); inputs.mkdir(parents=True, exist_ok=False)
    (inputs/'parents').mkdir()
    manifest = dict(study='C_direct_A_B_v1', created_utc=utc(), branches=list(BRANCHES), parents={},
                    selection='top five unique run winners by validation fitness; tests excluded',
                    muscle_weight_max=muscle_weight_max)
    for label, path in [('A', parent_a), ('B', parent_b)]:
        source = inputs/'parents'/f'{label}_source.json'; shutil.copy2(path, source)
        initial = inputs/'parents'/f'{label}_initial_C.json'
        manifest['parents'][label] = transfer(source, stage_spec(3)['configuration'], initial,
                                             restrict_muscle_weights=muscle_weight_max is not None)
    for branch in BRANCHES:
        label, stage = branch[0], int(branch[-1]); spec = stage_spec(stage)
        spec['training'].update(generations=max(generations), seed=42, workers=2)
        spec['sweep'] = dict(populations=list(populations), generations=list(generations))
        spec['configuration']['historical_protocol']['validation_generations'] = [30, 60, 100, *range(150, max(generations)+1, 50)]
        spec['selection'] = dict(status='pending', criterion='validation fitness', test_used_for_selection=False)
        spec['reference'] = None
        spec['source_parent'] = dict(file=f'parents/{label}_initial_C.json', sha256=file_hash(inputs/'parents'/f'{label}_initial_C.json'))
        spec['study'] = dict(branch=branch, independent=True, source_parent=label, cubic_initialization='zero',
                             bounds='unchanged C bounds for both branches' if muscle_weight_max is None else f'C bounds except both muscle w in [0, {muscle_weight_max}], linear',
                             fitness='unchanged v3_rate_quad')
        write_json(inputs/f'{branch}.json', spec)
    write_json(inputs/'manifest.json', manifest)
    return manifest


def plan(inputs=INPUTS, workers=2):
    specs = {b: exp.read(Path(inputs)/f'{b}.json') for b in BRANCHES}
    axes = specs[BRANCHES[0]]['sweep']
    if any(s['sweep'] != axes for s in specs.values()):
        raise ValueError('All branches must use the same grid')
    if workers < 1:
        raise ValueError('workers must be positive')
    rows = []
    for g in axes['generations']:
        for n in axes['populations']:
            if type(g) is not int or type(n) is not int or g < 1 or n < 3:
                raise ValueError('Invalid grid axes')
            for branch in BRANCHES:
                rows.append(dict(index=len(rows), branch=branch, stage=int(branch[-1]), population=n,
                    generations=g, workers=workers, run=f'{branch}/G{g}/N{n}', work=n*g))
    if len({r['run'] for r in rows}) != len(rows):
        raise ValueError('Duplicate grid entries')
    return rows


def code_hashes():
    return {**exp.source_hashes(), 'progress.py': file_hash(SOURCE/'progress.py')}


def freeze_runtime(root):
    """Keep multi-day training independent of subsequent edits in the working tree."""
    frozen=root/'source'
    if frozen.exists():return frozen
    temporary=root/'source.tmp'
    if temporary.exists():temporary.rename(root/f'source_interrupted_{time.time_ns()}')
    temporary.mkdir()
    for path in SOURCE.glob('*.py'):shutil.copy2(path,temporary/path.name)
    shutil.copy2(SOURCE/'requirements.txt',temporary/'requirements.txt')
    controller=temporary/'C_setpoint';controller.mkdir()
    shutil.copy2(exp.ROOT/'README.md',controller/'README.md')
    for name in ('src','configs','genomes'):
        shutil.copytree(exp.ROOT/name,controller/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (temporary/'README.md').write_text('Frozen C/shared-code runtime for this study. Inputs, results and logs are recorded in the parent directory.\n')
    temporary.rename(frozen)
    return frozen


def run_row(root, item):
    folder = root/item['run']; result = exp.read(folder/'result.json')
    payload = exp.read(folder/'best_genome.json')
    return {**item, 'selected_generation': result['selected_generation'],
            'physical_sha256': exp.array_hash(np.asarray(payload['physical'], dtype=float)),
            'genome_sha256': file_hash(folder/'best_genome.json'),
            **{f'{bank}_{key}': result[bank][key] for bank in ('training', 'validation', 'test')
               for key in ('fitness', 'success', 'cases')}}


def top_unique(rows, limit=5):
    """Stable validation ranking; test scores and plots cannot affect selection."""
    if limit < 1:
        raise ValueError('limit must be positive')
    selected, seen = [], set()
    for row in sorted(rows, key=lambda r: (-r['validation_fitness'], r['index'])):
        if row['physical_sha256'] in seen:
            continue
        seen.add(row['physical_sha256']); selected.append(row)
        if len(selected) == limit:
            break
    return selected


def status(root):
    root = Path(root); value = exp.read(root/'status.json')
    if value['status'] in ('cancelled', 'completed', 'failed'):
        return {**value, 'active_runs': []}
    active = []
    for item in exp.read(root/'plan.json')['runs']:
        p = root/item['run']/'training/progress.json'
        if not p.exists() or (root/item['run']/'complete.json').exists():
            continue
        try:
            progress = exp.read(p)
        except (ValueError, OSError):
            continue
        active.append(dict(branch=item['branch'], run=item['run'], **progress))
    return {**value, 'active_runs': active}


def run(inputs, output, jobs=8, workers=2, resume=False, logs=None, analyze_after=True):
    if jobs < 1:
        raise ValueError('jobs must be positive')
    inputs, root = Path(inputs).resolve(), Path(output).resolve()
    rows = plan(inputs, workers); hashes = code_hashes()
    input_hashes = {str(p.relative_to(inputs)): file_hash(p) for p in inputs.rglob('*.json')}
    logs = Path(logs or SOURCE/'log'/f'C_parent_sweep_{root.name}').resolve()
    if resume:
        recorded = exp.read(root/'plan.json')
        if recorded['runs'] != rows or recorded['input_hashes'] != input_hashes:
            raise ValueError('Resume grid or inputs changed')
        exp.verify_sources(recorded['sources'])
        logs = Path(recorded['logs'])
    else:
        root.mkdir(parents=True, exist_ok=False)
        shutil.copytree(inputs, root/'inputs')
        write_json(root/'plan.json', dict(runs=rows, input_hashes=input_hashes, sources=hashes,
            jobs=jobs, workers=workers, logs=str(logs), argv=sys.argv,
            total_population_generations=sum(r['work'] for r in rows)))
    lock = (root/'run.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logs.mkdir(parents=True, exist_ok=True)
    completed = {}
    for item in rows:
        folder = root/item['run']
        if (folder/'complete.json').exists():
            record = exp.read(folder/'complete.json')
            if record['genome_sha256'] != file_hash(folder/'best_genome.json'):
                raise ValueError('Completed genome changed')
            exp.verify_sources(exp.read(folder/'provenance.json')['code_sha256'])
            completed[item['index']] = run_row(root, item)
        elif folder.exists():
            dest=root/'interrupted'/f'{item["index"]:04d}_{time.time_ns()}'
            dest.parent.mkdir(exist_ok=True);shutil.move(str(folder), str(dest))
    started = time.monotonic(); initial_work = sum(r['work'] for r in completed.values())
    state = dict(status='running', started_utc=utc(), total=len(rows), completed=len(completed),
                 jobs=jobs, workers=workers, test_used_for_selection=False)
    def save():
        ordered = [completed[i] for i in sorted(completed)]
        work = sum(r['work'] for r in ordered); elapsed = time.monotonic()-started
        total_work = sum(r['work'] for r in rows)
        state.update(completed=len(ordered), updated_utc=utc(), completed_work=work,
                     total_work=total_work, elapsed_s_this_invocation=elapsed,
                     rough_remaining_s=(elapsed*(total_work-work)/(work-initial_work) if work>initial_work else None),
                     branches={b: dict(completed=sum(r['branch']==b for r in ordered), total=sum(r['branch']==b for r in rows),
                                       best=top_unique([r for r in ordered if r['branch']==b], 1)) for b in BRANCHES})
        write_csv(root/'summary.csv', ordered); write_json(root/'status.json', state)
    save()
    if SOURCE.resolve() != (root/'source').resolve():
        frozen=freeze_runtime(root)
        lock.close()
        command=[sys.executable,str(frozen/'C_setpoint/src/parent_sweep.py'),'run','--inputs',str(root/'inputs'),
                 '--output',str(root),'--jobs',str(jobs),'--workers',str(workers),'--resume']
        if not analyze_after:command.append('--no-analysis')
        subprocess.run(command,check=True)
        return exp.read(root/'status.json')
    def launch(item):
        exp.verify_sources(hashes)
        branch = item['branch']; folder = root/item['run']; folder.parent.mkdir(parents=True, exist_ok=True)
        for name in (f'{branch}.json',f'parents/{branch[0]}_initial_C.json'):
            if file_hash(root/'inputs'/name)!=input_hashes[name]:raise ValueError(f'Study input changed: {name}')
        command = [sys.executable, str(exp.ROOT/'src/experiment.py'), 'train', '--stage', str(item['stage']),
            '--config', str(root/'inputs'/f'{branch}.json'), '--parent', str(root/'inputs/parents'/f'{branch[0]}_initial_C.json'),
            '--population', str(item['population']), '--generations', str(item['generations']),
            '--workers', str(workers), '--output', str(folder)]
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS=str(workers),NUMBA_NUM_THREADS=str(workers))
        start=time.monotonic()
        with (logs/f'{item["index"]:04d}_{branch}.log').open('w') as stream:
            stream.write(' '.join(command)+'\n');stream.flush()
            subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        exp.verify_sources(hashes)
        result=run_row(root,item);write_json(folder/'complete.json',dict(genome_sha256=result['genome_sha256'], elapsed_s=time.monotonic()-start,command=command))
        return result
    try:
        with ProgressBar(len(rows), 'C parent sweep: runs', initial=len(completed)) as bar, ThreadPoolExecutor(max_workers=jobs) as pool:
            pending={pool.submit(launch,item):item for item in rows if item['index'] not in completed}
            for future in as_completed(pending):
                try:
                    result=future.result()
                except BaseException:
                    for task in pending:task.cancel()
                    raise
                completed[result['index']]=result;save();bar.update(len(completed))
        state.update(status='training_completed',finished_training_utc=utc());save()
        if analyze_after:
            state['status']='analyzing';save()
            analyze(root, workers=workers)
            state.update(status='completed',finished_utc=utc());save()
    except BaseException as error:
        state.update(status='failed',error=repr(error));save();raise
    finally:
        lock.close()
    return state


def cycle_frequency(times, values, min_span=.05):
    """Require three prominent peaks; report missing rather than zero for slow/drifting signals."""
    from scipy.signal import detrend, find_peaks
    if len(values)<4 or np.ptp(values)<min_span:
        return None
    values=detrend(values);span=float(np.diff(np.percentile(values,[5,95]))[0])
    peaks,_=find_peaks(values,prominence=max(min_span/2,.2*span))
    if len(peaks)<3:return None
    return float((len(peaks)-1)/(times[peaks[-1]]-times[peaks[0]]))


def trace_diagnostics(trace, case, metrics, duration=10., window=2., angle_tolerance=5.):
    """Separate bias/ripple/drift and angle/speed failures; diagnostic tolerances never select genomes."""
    t=trace[:,0];error=np.degrees(trace[:,1]-case[0]);speed=trace[:,2]
    survived=bool(len(t)>1 and t[-1]>=duration-1e-10 and abs(trace[-1,1])<=ANGLE_LIMIT)
    deadline=min(3.,duration-window);after=t>deadline+1e-12
    late=(t>max(0.,duration-5.)+1e-12)
    angle_ok=bool(survived and np.all(abs(error[after])<=angle_tolerance))
    speed_ok=bool(survived and np.all(abs(speed[after])<=SETTLE_SPEED))
    row=dict(target_deg=float(np.degrees(case[0])),initial_angle_deg=float(np.degrees(case[1])),initial_speed_rad_s=float(case[2]),
        survived=survived,strict_success=bool(metrics[5]),angle_ok_after_deadline=angle_ok,speed_ok_after_deadline=speed_ok,
        speed_only_failure=bool(survived and angle_ok and not speed_ok),rate_F_hz=float(metrics[11]),rate_E_hz=float(metrics[12]),
        late_bias_deg=None,late_ripple_p95_deg=None,late_abs_error_p95_deg=None,late_drift_deg_s=None,
        angle_frequency_hz=None,muscle_F_frequency_hz=None,muscle_E_frequency_hz=None,
        oscillation_tolerant_diagnostic=False)
    if not survived or late.sum()<4:return row
    x=error[late];time_late=t[late];bias=float(x.mean());drift=float(np.polyfit(time_late-time_late.mean(),x,1)[0])
    p95=float(np.percentile(abs(x),95))
    row.update(late_bias_deg=bias,late_ripple_p95_deg=float(np.percentile(abs(x-bias),95)),late_abs_error_p95_deg=p95,
        late_drift_deg_s=drift,angle_frequency_hz=cycle_frequency(time_late,x),
        muscle_F_frequency_hz=cycle_frequency(time_late,trace[late,3],min_span=1e-6),
        muscle_E_frequency_hz=cycle_frequency(time_late,trace[late,4],min_span=1e-6),
        oscillation_tolerant_diagnostic=bool(abs(bias)<=2. and p95<=5. and abs(drift)<=.2))
    return row


def diagnostic_indices(cases):
    """Every target, three angle ranks (low/middle/high); no outcome-based case selection."""
    indices=[]
    for target in np.unique(cases[:,0]):
        subset=np.flatnonzero(cases[:,0]==target);order=subset[np.argsort(cases[subset,1],kind='stable')]
        indices.extend(order[np.linspace(0,len(order)-1,3,dtype=int)].tolist())
    return np.asarray(indices,dtype=int)


def dynamics(spec, genome_path, output, evaluation):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    genome,unit=exp.load_solution(genome_path);physical,command=genome.decode(unit)
    cases=exp.make_banks(spec['configuration'])['test'];sim=spec['configuration']['simulation']
    indices=diagnostic_indices(cases);targets=np.unique(cases[:,0])
    plot_targets=targets[np.linspace(0,len(targets)-1,9,dtype=int)]
    # Include unseen intermediate targets adjacent to zero and the extrema.
    if len(targets)==17:plot_targets=targets[[0,1,4,7,8,9,12,15,16]]
    figures={key:plt.subplots(3,3,figsize=(12,9),layout='constrained') for key in ('trajectory','late_error','phase')}
    records=[];samples={};colors=['#1966a6','#a95600','#308447']
    for index in indices:
        case=cases[index];current=genome.currents(command,case[None])[0]
        metrics,trace=simulate(physical,case,genome.controller.mechanics,currents=current,duration_s=sim['duration_s'],
            fitness_window_s=sim['fitness_window_s'],settle_angle_deg=sim['settle_angle_deg'],stride=1)
        row=trace_diagnostics(trace,case,metrics,sim['duration_s'],sim['fitness_window_s'],sim['settle_angle_deg'])
        row['case_index']=int(index);records.append(row)
        if case[0] not in plot_targets:continue
        panel=int(np.flatnonzero(plot_targets==case[0])[0]);rank=int(np.flatnonzero(indices[cases[indices,0]==case[0]]==index)[0])
        short=trace[::100];samples[f'case_{index}']=short
        late=short[:,0]>max(0.,sim['duration_s']-5.)
        label=f'initial angle {np.degrees(case[1]):+.1f}°'
        figures['trajectory'][1].flat[panel].plot(short[:,0],np.degrees(short[:,1]),color=colors[rank],lw=.8,label=label)
        figures['late_error'][1].flat[panel].plot(short[late,0],np.degrees(short[late,1]-case[0]),color=colors[rank],lw=.8)
        figures['phase'][1].flat[panel].plot(np.degrees(short[late,1]-case[0]),short[late,2],color=colors[rank],lw=.8)
    for key,(fig,axes) in figures.items():
        for target,ax in zip(plot_targets,axes.flat):
            target_deg=float(np.degrees(target));ax.set_title(f'Target {target_deg:+g}°');ax.grid(alpha=.2)
            if key=='trajectory':ax.axhline(target_deg,color='black',ls='--',lw=.8);ax.set(xlabel='Time, s',ylabel='Angle, degrees')
            elif key=='late_error':ax.axhspan(-5,5,color='grey',alpha=.12);ax.axhline(0,color='black',lw=.5);ax.set(xlabel='Time, s',ylabel='Error, degrees')
            else:ax.axvline(0,color='black',lw=.5);ax.set(xlabel='Angle error, degrees',ylabel='Angular speed, rad/s')
        figures['trajectory'][1].flat[0].legend(fontsize=6)
        fig.suptitle(f'{output.parent.name}, {output.name}; fixed test conditions; {key.replace("_"," ")}')
        fig.savefig(output/f'{key}.png',dpi=150);plt.close(fig)
    np.savez_compressed(output/'plotted_traces.npz',**samples)
    write_csv(output/'oscillations.csv',records)
    diagnostic=dict(cases=len(records),selection='all 17 targets, three ordered initial-angle ranks; plots show nine target ranks',
        analysis_window_s=min(5.,sim['duration_s']),strict_success=sum(r['strict_success'] for r in records),
        survived=sum(r['survived'] for r in records),speed_only_failures=sum(r['speed_only_failure'] for r in records),
        oscillation_tolerant=sum(r['oscillation_tolerant_diagnostic'] for r in records),
        tolerable_but_strict_failed=sum(r['oscillation_tolerant_diagnostic'] and not r['strict_success'] for r in records),
        diagnostic_definition='survives; final 5 s mean error <=2 deg, P95 absolute error <=5 deg, absolute linear drift <=0.2 deg/s; no speed cutoff',
        not_a_replacement_fitness=True)
    write_json(output/'diagnostics.json',diagnostic)
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained');rows=evaluation['banks']['test']['targets']
    x=[r['target_deg'] for r in rows]
    axes[0].plot(x,[r['success']/r['cases'] for r in rows],'.-');axes[0].set_ylabel('Strict success fraction')
    axes[1].plot(x,[r['mean_late_rmse_deg'] for r in rows],'.-');axes[1].set_ylabel('Late RMSE, degrees')
    for i,label in enumerate(('Flexor','Extensor')):axes[2].plot(x,[r['mean_late_rate_hz'][i] for r in rows],'.-',label=label)
    axes[2].set_ylabel('Mean firing rate, Hz');axes[2].legend()
    for ax in axes:ax.set_xlabel('Target angle, degrees');ax.grid(alpha=.2)
    fig.savefig(output/'targets.png',dpi=150);plt.close(fig)
    return diagnostic


def analyze(output, workers=2, partial=False, limit=5):
    root=Path(output).resolve();rows=[]
    exp.verify_sources(exp.read(root/'plan.json')['sources'])
    for item in exp.read(root/'plan.json')['runs']:
        if (root/item['run']/'complete.json').exists():rows.append(run_row(root,item))
    total=len(exp.read(root/'plan.json')['runs'])
    if len(rows)!=total and not partial:raise ValueError('Full sweep must complete before final selection')
    directory=root/('analysis_partial_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') if partial else 'analysis')
    directory.mkdir(parents=True,exist_ok=True)
    selection={b:top_unique([r for r in rows if r['branch']==b],limit) for b in BRANCHES}
    write_json(directory/'selection.json',dict(partial=partial,completed_runs=len(rows),total_runs=total,selection=selection,
        criterion='validation only; exact physical-genome deduplication; stable grid ties; no test/plot selection'))
    summaries=[];baselines={};progress=dict(status='running',partial=partial,completed_genomes=0,total_genomes=sum(map(len,selection.values())))
    write_json(directory/'status.json',progress)
    for branch,selected in selection.items():
        if not selected:continue
        branch_dir=directory/branch;branch_dir.mkdir(parents=True,exist_ok=True)
        baseline=exp.evaluate(exp.read(root/'inputs'/f'{branch}.json'),root/'inputs/parents'/f'{branch[0]}_initial_C.json',workers)
        baselines[branch]=baseline;write_json(branch_dir/'parent_evaluation.json',baseline)
        for rank,row in enumerate(selected,1):
            dest=directory/branch/f'rank{rank:02d}';dest.mkdir(parents=True,exist_ok=True)
            source=root/row['run'];copy=dest/'genome.json';shutil.copy2(source/'best_genome.json',copy)
            spec=exp.read(source/'stage.json');evaluation=exp.evaluate(spec,copy,workers)
            for bank in ('training','validation','test'):
                if evaluation['banks'][bank]['fitness']!=row[f'{bank}_fitness']:raise AssertionError('Independent evaluation differs')
            write_json(dest/'evaluation.json',evaluation)
            diagnostic=dynamics(spec,copy,dest,evaluation)
            item={**row,'rank':rank,'directory':str(dest.relative_to(root)),'diagnostics':diagnostic,'evaluation':evaluation}
            summaries.append(item);write_json(directory/'top5.json',summaries)
            progress['completed_genomes']+=1;write_json(directory/'status.json',progress)
    report=['# Direct C3/C4/C5 learning from A and B', '',
        f'Status: {"PARTIAL, provisional ranking" if partial else "complete"}; {len(rows)}/{total} trainings.', '',
        'Each branch starts from its copied A or B controller with zero cubic currents. Effective bounds and any explicit parent weight adjustments are recorded in inputs/manifest.json and the six study configs. Fitness is unchanged.',
        'Five unique run winners per branch are selected only by validation fitness. Every selected winner is independently evaluated again.', '',
        '| Branch/rank | M × G; selected generation | Train fitness | Validation fitness | Test fitness | Test success | Mean F/E Hz | Both active |',
        '|---|---|---|---|---|---|---|---|']
    for row in summaries:
        test=row['evaluation']['banks']['test'];rates=test['mean_late_rate_hz'];folder=Path(row['directory']).relative_to(directory.relative_to(root))
        report.append(f'| [{row["branch"]}/{row["rank"]}]({folder}/genome.json) | {row["population"]} × {row["generations"]}; g{row["selected_generation"]} | '
            f'{row["training_fitness"]:.6f} | {row["validation_fitness"]:.6f} | {row["test_fitness"]:.6f} | {test["success"]}/{test["cases"]} | '
            f'{rates[0]:.2f}/{rates[1]:.2f} | {test["both_active_late_cases"]}/{test["cases"]} |')
    for branch,selected in selection.items():
        if len(selected)<limit:report += ['',f'{branch}: only {len(selected)} unique completed run winners are available; duplicate physical genomes are not counted twice.']
    report += ['', '## Prepared parents on the same banks', '',
        '| Branch | Train fitness | Validation fitness | Test fitness | Test success |', '|---|---|---|---|---|']
    for branch,evaluation in baselines.items():
        banks=evaluation['banks'];test=banks['test']
        report.append(f'| {branch} | {banks["training"]["fitness"]:.6f} | {banks["validation"]["fitness"]:.6f} | {test["fitness"]:.6f} | {test["success"]}/{test["cases"]} |')
    report += ['', '## Oscillation diagnosis', '',
        'Task evaluation above uses all 408 test episodes. The diagnostic below uses 51 predefined episodes per genome: all 17 targets and three initial-angle ranks. Plots show nine targets, including unseen intermediate targets. Conditions are chosen without considering outcomes.', '',
        '| Branch/rank | Diagnostic strict successes / 51 | Speed-only failures | Tolerable late motion / 51 | Tolerable but strict failed |',
        '|---|---|---|---|---|']
    for row in summaries:
        d=row['diagnostics'];report.append(f'| {row["branch"]}/{row["rank"]} | {d["strict_success"]}/{d["cases"]} | {d["speed_only_failures"]} | {d["oscillation_tolerant"]}/{d["cases"]} | {d["tolerable_but_strict_failed"]} |')
    report += ['', 'The diagnostic requires survival, final-5-second mean error within ±2°, P95 absolute error ≤5°, and absolute drift ≤0.2°/s. It does not impose a speed cutoff. It is not the training fitness and was not used for ranking.', '',
        'Current fitness includes a pointwise exp(-(error/3°)^2) late reward (weight 0.45), and a strict success bonus (weight 0.15) requiring angle error ≤5° and speed ≤0.35 rad/s continuously after 3 s. A centered ±3° sinusoid at 2 Hz exceeds the speed threshold while remaining inside the angle tolerance.', '',
        'A candidate follow-up could score mean angular bias separately from ripple amplitude, use an explicit acceptable angle tube, and replace the binary settling bonus with time-in-tube. Coactivation/rate penalties and invalid-individual handling should remain unchanged. Such a fitness requires a separate controlled training comparison; these diagnostics do not establish its benefit.', '']
    eligible=sum(r['diagnostics']['tolerable_but_strict_failed'] for r in summaries)
    report.append(f'Observed tolerant-but-strict-failed diagnostic episodes: **{eligible}**. '
        +('This supports investigating whether the settling/oscillation terms are too strict for these trajectories.' if eligible else
          'These sampled trajectories do not provide evidence that accepting small centered oscillations alone would resolve the failures. Inspect bias, drift and falls before softening fitness.'))
    for row in summaries:
        folder=Path(row['directory']).relative_to(directory.relative_to(root))
        report += ['',f'## {row["branch"]}, rank {row["rank"]}', '',
            f'[Genome]({folder}/genome.json) · [Evaluation]({folder}/evaluation.json) · [Oscillation statistics]({folder}/oscillations.csv)', '',
            f'![All-target test performance]({folder}/targets.png)', f'![Trajectories]({folder}/trajectory.png)',
            f'![Final-window angle errors]({folder}/late_error.png)',f'![Late phase portraits]({folder}/phase.png)']
    (directory/'README.md').write_text('\n'.join(report)+'\n')
    progress['status']='completed';write_json(directory/'status.json',progress)
    return dict(directory=str(directory),genomes=len(summaries),partial=partial)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--parent-a',type=Path,required=True);p.add_argument('--parent-b',type=Path,required=True);p.add_argument('--inputs',type=Path,default=INPUTS);p.add_argument('--muscle-weight-max',type=float)
    p=sub.add_parser('plan');p.add_argument('--inputs',type=Path,default=INPUTS);p.add_argument('--workers',type=int,default=2)
    p=sub.add_parser('run');p.add_argument('--inputs',type=Path,default=INPUTS);p.add_argument('--output',type=Path,required=True);p.add_argument('--jobs',type=int,default=8);p.add_argument('--workers',type=int,default=2);p.add_argument('--logs',type=Path);p.add_argument('--resume',action='store_true');p.add_argument('--no-analysis',action='store_true')
    p=sub.add_parser('status');p.add_argument('--output',type=Path,required=True);p.add_argument('--json',action='store_true')
    p=sub.add_parser('analyze');p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=2);p.add_argument('--partial',action='store_true');p.add_argument('--limit',type=int,default=5)
    args=parser.parse_args(argv)
    if args.command=='prepare':result=prepare(args.parent_a,args.parent_b,args.inputs,muscle_weight_max=args.muscle_weight_max)
    elif args.command=='plan':
        rows=plan(args.inputs,args.workers);result=dict(total=len(rows),branches={b:sum(r['branch']==b for r in rows) for b in BRANCHES},population_generations=sum(r['work'] for r in rows),populations=sorted({r['population'] for r in rows}),generations=sorted({r['generations'] for r in rows}))
    elif args.command=='run':result=run(args.inputs,args.output,args.jobs,args.workers,args.resume,args.logs,not args.no_analysis)
    elif args.command=='status':
        result=status(args.output)
        if not args.json:
            print(f'{result["status"]}: {result["completed"]}/{result["total"]} trainings; jobs={result["jobs"]}, workers={result["workers"]}')
            if result.get('rough_remaining_s') is not None:print(f'Rough remaining time: {result["rough_remaining_s"]/3600:.1f} hours (population × generations extrapolation)')
            for name,row in result['branches'].items():
                best=f'; best validation {row["best"][0]["validation_fitness"]:.6f}' if row['best'] else ''
                print(f'{name}: {row["completed"]}/{row["total"]}{best}')
            for row in result['active_runs']:print(f'{row["run"]}: {row["generation"]}/{row["generations"]} generations')
            if result.get('error'):print(result['error'])
            return result
    else:result=analyze(args.output,args.workers,args.partial,args.limit)
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__':main()

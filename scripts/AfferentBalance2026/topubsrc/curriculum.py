"""Sequential A curriculum: fresh small-angle GA, screening, parent-pool GA.

Use ``python run.py curriculum A --help``. Each training phase uses the shared
GA and numerical model. Only validation checkpoints enter either selection;
test activity is diagnostic. The gate is a terminal scientific outcome, not
an invitation to change the threshold or start another search automatically.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import zipfile

import numba
import numpy as np

from evolution import HERE, make_genome, run_training, validate_search, write_csv
from genome import file_hash, load_solution, write_json
from model import balance_banks, evaluate_population

DEFAULT_PROTOCOL = None  # Retired A trial; pass an explicit protocol.
PHASES = {'small': '01_small', 'large': '03_large'}


def now():
    return datetime.now(timezone.utc).isoformat()


def phase_config(base, protocol, phase):
    """Change only the episode domain and bank seeds; keep all genes identical."""
    config = deepcopy(base)
    spec = protocol[phase]
    config['simulation'].update(
        initial_conditions={key: spec[key] for key in ('angle_range_deg', 'speed_range_rad_s')},
        bank_seeds=spec['bank_seeds'])
    return config


def phase_plan(protocol, phase, workers):
    """Stable grid order also resolves all validation ties: G, N, seed, p."""
    grid, spec = protocol['grid'], protocol[phase]
    plan = []
    for generations, population, seed, probability in product(
            grid['generations'], grid['populations'], grid['seeds'], grid['mutation_probabilities']):
        settings = dict(protocol['training'], population=population, generations=generations,
                        seed=seed, mutation_probability=probability, workers=workers,
                        **{key:spec[key] for key in ('initial_sigma','sigma_start','sigma_end')})
        validate_search(settings)
        plan.append(dict(profile=f'A:curriculum_{phase}', training=settings,
                         run=f'expanded_A/G{generations}/N{population}_p{probability:g}_seed{seed}'))
    if len({item['run'] for item in plan}) != len(plan) or not plan:
        raise ValueError('Grid axes must be nonempty and contain no duplicate runs')
    return plan


def load_protocol(path, workers, jobs):
    """Validate both phases and the stopping rule before writing or training."""
    if path is None:
        raise ValueError("The old A curriculum profile was removed; provide --protocol explicitly")
    path = Path(path).resolve()
    protocol = json.loads(path.read_text())
    base = json.loads((path.parent/protocol['genome_config']).read_text())
    if protocol['schema'] != 'afferent_curriculum_v1' or protocol['experiment'] != 'A':
        raise ValueError('Expected an A curriculum protocol')
    if base['experiment'] != 'A_balance' or jobs < 1:
        raise ValueError('Expected A_balance and a positive process count')
    plans = {}
    for phase in PHASES:
        config = phase_config(base, protocol, phase)
        make_genome(config)
        balance_banks(config['simulation'])
        plans[phase] = phase_plan(protocol, phase, workers)
    screen = protocol['screening']
    lo, hi, count = (screen[key] for key in ('minimum_parents','maximum_parents','candidate_count'))
    if any(type(x) is not int for x in (lo, hi, count)) or not 1 <= lo <= hi <= count:
        raise ValueError('Expected 1 <= minimum parents <= maximum parents <= candidates')
    if hi > min(protocol['grid']['populations']):
        raise ValueError('Every population must have space for the entire parent pool')
    if not np.isfinite(screen['fitness_threshold']) or not 0 <= screen['fitness_threshold'] <= 1:
        raise ValueError('Screening threshold must be finite and in [0, 1]')
    seeds = [seed for phase in PHASES for seed in protocol[phase]['bank_seeds'].values()]
    seeds.append(screen['seed'])
    if len(set(seeds)) != 7:
        raise ValueError('Use seven independent seeds for the banks and screening')
    screening_cases(base, screen)
    for key in ('initial_sigma', 'sigma_start', 'sigma_end'):
        if protocol['large'][key] != protocol['small'][key]/2:
            raise ValueError(f'The agreed curriculum halves {key} for fine-tuning')
    return protocol, base, plans


def screening_cases(base, spec):
    """Independent validation-only LHS bank covering the medium rectangle."""
    simulation = deepcopy(base['simulation'])
    simulation.update(initial_conditions={key:spec[key] for key in
                                          ('angle_range_deg','speed_range_rad_s')},
                      validation_count=spec['count'])
    simulation['bank_seeds']['validation'] = spec['seed']
    return balance_banks(simulation)['validation']


def code_hashes():
    return {str(path.relative_to(HERE)):file_hash(path) for path in
            sorted([*HERE.glob('*.py'), *HERE.glob('*/experiment.py')])}


def check_code(expected):
    if code_hashes() != expected:
        raise ValueError('Source changed during the curriculum; restore source_snapshot.zip')


def worker(path):
    """Run one recorded job in its own Numba process, then replay test activity."""
    from A_balance.src.experiment import make_banks
    from run import activity
    job = json.loads(Path(path).read_text())
    check_code(job['code_sha256'])
    extra = {}
    if job.get('pool'):
        source = Path(job['pool'])
        if file_hash(source) != job['pool_sha256']:
            raise ValueError('Changed selected-parent pool')
        record = json.loads(source.read_text())
        extra = dict(initial_pool=np.asarray(record['normalized']), pool_source=source)
    run_training(job['configuration'], job['training'], job['output'], make_banks, **extra)
    check_code(job['code_sha256'])
    activity(job['output'])


def execute_phase(root, phase, config, plan, state, pool=None):
    """Finish every search in a phase before exporting or entering the next."""
    from run import refresh_study, live_leaderboard, export_configured_grid
    folder = root/PHASES[phase]
    folder.mkdir()
    (folder/'logs').mkdir()
    (folder/'jobs').mkdir()
    write_json(folder/'genome_cfg.json', config)
    np.savez_compressed(folder/'cases.npz', **balance_banks(config['simulation']))
    phase_state = dict(status='running', expected=len(plan), completed=0, runs=plan,
                       started_utc=now(), initialization='configuration' if pool is None else 'explicit_population_pool')
    pool_digest = file_hash(pool) if pool else None
    if pool:phase_state['pool_sha256'] = pool_digest
    write_json(folder/'study.json', phase_state)
    state.update(phase=phase, status='running')
    state['stages'][phase].update(status='running', started_utc=now())
    save_status(root, state)
    def execute(item):
        check_code(state['code_sha256'])
        if pool and file_hash(pool) != pool_digest:
            raise ValueError('Selected parents changed during fine-tuning')
        name = item['run'].replace('/', '_')
        job_path = folder/'jobs'/f'{name}.json'
        write_json(job_path, dict(configuration=config, training=item['training'],
                                 output=str(folder/item['run']), code_sha256=state['code_sha256'],
                                 pool=str(pool) if pool else None,
                                 pool_sha256=pool_digest))
        with (folder/'logs'/f'{name}.log').open('w') as log:
            subprocess.run([sys.executable, str(HERE/'curriculum.py'), '--worker', str(job_path)],
                           cwd=HERE, stdout=log, stderr=subprocess.STDOUT, check=True,
                           env={**os.environ, 'OPENBLAS_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'})
        return item
    remaining = iter(plan)
    # Bound the submitted queue so a failure cannot start hundreds more jobs.
    with ThreadPoolExecutor(max_workers=state['jobs']) as executor:
        active = {executor.submit(execute, item) for item in
                  [next(remaining, None) for _ in range(min(state['jobs'],len(plan)))] if item}
        try:
            while active:
                done, active = wait(active, timeout=15, return_when=FIRST_COMPLETED)
                for future in done:
                    item = future.result()
                    phase_state['completed'] += 1
                    print(f'{phase}: {phase_state["completed"]}/{len(plan)} {item["run"]}', flush=True)
                if done:
                    refresh_study(folder, plan, readme_marker=None)
                report = live_leaderboard(folder, plan, persist=True, update_project_readmes=False)
                state['stages'][phase].update(completed=phase_state['completed'])
                state['active_runs'] = report['active']
                write_json(folder/'study.json', phase_state)
                save_status(root, state)
                for _ in done:
                    item = next(remaining, None)
                    if item is not None:active.add(executor.submit(execute, item))
        except BaseException as exc:
            for future in active:future.cancel()
            phase_state.update(status='failed', error=str(exc))
            write_json(folder/'study.json', phase_state)
            raise
    check_code(state['code_sha256'])
    refresh_study(folder, plan, readme_marker=None)
    export_configured_grid(folder, 'A')
    phase_state.update(status='completed', finished_utc=now())
    write_json(folder/'study.json', phase_state)
    state['stages'][phase].update(status='completed', finished_utc=now())
    save_status(root, state)


def select_candidates(folder, plan, config, count):
    """Take top distinct controllers from ALL saved validation checkpoints.

    Identical physical vectors count once. Ties keep the earliest run,
    checkpoint and individual in deterministic order; test files are not read.
    A bounded top-k list avoids retaining every checkpoint in memory.
    """
    codec = make_genome(config)
    best, seen, ordinal = [], set(), 0
    for item in plan:
        training = folder/item['run']/'training'
        with np.load(training/'baseline_validation.npz') as data:
            score = float(data['scores'][0])
        _, unit = load_solution(training/'initial_genome.json')
        checkpoints = [(0, unit[None], np.array([score]))]
        paths = sorted(training.glob('validation_*.npz'))
        def rows():
            yield from checkpoints
            for path in paths:
                with np.load(path) as data:
                    yield int(path.stem.split('_')[-1]), data['normalized'], data['scores']
        for generation, population, scores in rows():
            for index, (unit, score) in enumerate(zip(population, scores)):
                ordinal += 1
                if not np.isfinite(score):raise ValueError('Nonfinite checkpoint fitness')
                physical = codec.decode(unit)[0]
                key = hashlib.sha256(np.asarray(physical, dtype='<f8').tobytes()).hexdigest()
                if key in seen:continue
                seen.add(key)
                record = dict(source_run=item['run'], generation=generation, individual=index,
                              validation_fitness=float(score), physical_sha256=key, order=ordinal,
                              training=item['training'], normalized=unit.tolist())
                best.append(record)
                best.sort(key=lambda row:(-row['validation_fitness'], row['order']))
                del best[count:]
    output = folder/'candidates'
    output.mkdir()
    for rank, record in enumerate(best, 1):
        record['rank'] = rank
        record['genome'] = f'candidates/rank_{rank:02d}.json'
        unit = record.pop('normalized')
        codec.save(folder/record['genome'], unit, selection='small validation only', **record)
        record['genome_sha256'] = file_hash(folder/record['genome'])
    write_json(folder/'candidates.json', dict(requested=count, selected=len(best),
               distinct_evaluated=len(seen), test_used_for_selection=False, candidates=best))
    return best


def eligible_parents(rows, spec):
    """Apply an inclusive threshold and a hard minimum; no fallback parents."""
    eligible = sorted([row for row in rows if row['screening_fitness'] >= spec['fitness_threshold']],
                      key=lambda row:(-row['screening_fitness'], row['rank']))
    passed = len(eligible) >= spec['minimum_parents']
    return eligible[:spec['maximum_parents']] if passed else [], len(eligible)


def screen_candidates(root, candidates, config, protocol, workers):
    """Validate fixed candidates once on the medium bank, then freeze parents."""
    folder = root/'02_screening'
    folder.mkdir()
    spec = protocol['screening']
    cases = screening_cases(config, spec)
    codec = make_genome(config)
    # Gene encodings are identical across phases: preserve exact coordinates.
    units = []
    for row in candidates:
        path = root/PHASES['small']/row['genome']
        if file_hash(path) != row['genome_sha256']:raise ValueError('Changed candidate')
        source, unit = load_solution(path)
        np.testing.assert_array_equal(codec.decode(unit)[0], source.decode(unit)[0])
        units.append(unit)
    units = np.asarray(units)
    numba.set_num_threads(workers)
    scores, metrics = evaluate_population(codec, units, cases, config['simulation']['duration_s'])
    np.savez_compressed(folder/'validation.npz', cases=cases, normalized=units, scores=scores, metrics=metrics)
    rows = [dict(row, screening_fitness=float(score), screening_success=int(measured[:,5].sum()),
                 screening_completed=int((measured[:,1]>=config['simulation']['duration_s']-1e-8).sum()),
                 screening_cases=len(cases)) for row,score,measured in zip(candidates,scores,metrics)]
    parents, count = eligible_parents(rows, spec)
    report = dict(status='passed' if parents else 'stopped_at_screening', eligible=count,
                  selected=len(parents), threshold=spec['fitness_threshold'],
                  minimum_parents=spec['minimum_parents'], maximum_parents=spec['maximum_parents'],
                  test_used_for_selection=False, candidates=rows, parents=parents)
    write_json(folder/'selection.json', report)
    write_csv(folder/'scores.csv', [{k:v for k,v in row.items() if k!='training'} for row in rows])
    if parents:
        write_json(folder/'parents.json', dict(origin='current_curriculum', external_archive_genomes_used=False,
                   selection='independent medium validation only', parents=parents,
                   normalized=[units[row['rank']-1].tolist() for row in parents],
                   screening_sha256=file_hash(folder/'validation.npz')))
    return report


def save_status(root, state):
    """Persist progress and the selected-run train/validation/test tables."""
    state['updated_utc'] = now()
    write_json(root/'study.json', state)
    lines = ['# A: последовательное обучение', '', f'Состояние: **{state["status"]}**, этап: `{state["phase"]}`.',
             '', 'Команда запуска из `topubsrc`:', '', '```bash', shlex.join(state['command']), '```', '',
             'Протокол: [protocol.json](protocol.json); исходная конфигурация: [genome_cfg.json](genome_cfg.json).',
             'Описание алгоритма, начальной популяции и всех гиперпараметров: [A README](../../A_balance/README.md).', '',
             'Начало с параметров конфигурации; внешние обученные геномы не используются. На дообучение поступают',
             'только 5–10 геномов этой серии, прошедших независимую валидацию ±20° с F ≥ 0,6.',
             'Тесты и активность не участвуют в отборе. При менее пяти подходящих кандидатах расчёт останавливается.', '',
             '| Этап | Состояние | Завершено / всего |', '|---|---|---:|']
    for name, stage in state['stages'].items():
        lines.append(f'| {name} | {stage["status"]} | {stage.get("completed",0)} / {stage.get("expected","—")} |')
    if state.get('reason'):lines += ['', state['reason']]
    if state.get('error'):lines += ['', f'Ошибка: {state["error"]}']
    lines += ['', '| Этап; победитель по validation | Train F; успех | Validation F; успех | Test F; успех |',
              '|---|---:|---:|---:|']
    links = []
    for phase, name in PHASES.items():
        selection = root/name/'selection.json'
        if selection.exists():
            record = json.loads(selection.read_text())
            result = record['result']
            cells = [f'{result[b]["fitness"]:.6f}; {result[b]["success"]}/{result[b]["cases"]}'
                     for b in ('training','validation','test')]
            lines.append(f'| {phase}; `{record["source_run"]}` | '+ ' | '.join(cells)+' |')
        else:lines.append(f'| {phase} | ещё нет | ещё нет | ещё нет |')
        if (root/name).exists():
            links += ['', f'[{phase}: все завершённые запуски]({name}/RESULTS.md); '
                      f'[текущие лидеры и гиперпараметры]({name}/leaderboard.md).']
    lines += links
    gate = root/'02_screening/selection.json'
    if gate.exists():
        report = json.loads(gate.read_text())
        lines += ['', f'Проверка ±20°: прошли {report["eligible"]}/{len(report["candidates"])}; '
                  f'выбраны {report["selected"]}.', '',
                  '| Кандидат | F малой validation | F ±20° | Успех ±20° |', '|---|---:|---:|---:|']
        for row in sorted(report['candidates'], key=lambda r:(-r['screening_fitness'],r['rank'])):
            lines.append(f'| {row["rank"]} | {row["validation_fitness"]:.6f} | {row["screening_fitness"]:.6f} | '
                         f'{row["screening_success"]}/{row["screening_cases"]} |')
    (root/'README.md').write_text('\n'.join(lines)+'\n')


def status(root):
    """Read progress without changing a running study or its result files."""
    from run import live_leaderboard
    root = Path(root).resolve()
    state = json.loads((root/'study.json').read_text())
    print(json.dumps({key:state[key] for key in ('status','phase','stages')}, indent=2))
    for phase, name in PHASES.items():
        path = root/name/'study.json'
        if path.exists():
            report = live_leaderboard(root/name,json.loads(path.read_text())['runs'])
            print(phase, report['markdown'])
    return state


def curriculum(output, protocol_path=DEFAULT_PROTOCOL, workers=10, jobs=2, plan_only=False):
    """Run the agreed three stages in order, terminating on a failed gate."""
    protocol, base, plans = load_protocol(protocol_path, workers, jobs)
    summary = dict(study='A_curriculum', external_archive_genomes_used=False,
                   searches_per_phase={p:len(plan) for p,plan in plans.items()},
                   training_individual_evaluations_per_phase={p:sum(i['training']['population']*
                       i['training']['generations'] for i in plan) for p,plan in plans.items()},
                   protocol=protocol)
    if plan_only:
        print(json.dumps(summary, indent=2));return summary
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    write_json(root/'genome_cfg.json', base)
    effective = dict(protocol, genome_config='genome_cfg.json')
    write_json(root/'protocol.json', effective)
    command = ['python','run.py','curriculum','A','--protocol',str(Path(protocol_path).resolve()),
               '--output',str(output),'--workers',str(workers),'--jobs',str(jobs)]
    state = dict(summary, status='running', phase='small', started_utc=now(), jobs=jobs, workers=workers,
                 code_sha256=code_hashes(), protocol_sha256=file_hash(root/'protocol.json'),
                 configuration_sha256=file_hash(root/'genome_cfg.json'), command=command,
                 stages={p:dict(status='not_started',completed=0,expected=len(plan)) for p,plan in plans.items()})
    state['stages']['screening'] = dict(status='not_started', expected=protocol['screening']['candidate_count'])
    state['stages'] = {name:state['stages'][name] for name in ('small','screening','large')}
    with zipfile.ZipFile(root/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for name in state['code_sha256']:archive.write(HERE/name,name)
        for path in [*HERE.glob('requirements*.txt'), HERE/'A_balance/README.md',
                     root/'protocol.json', root/'genome_cfg.json']:
            if path.is_file():archive.write(path, str(path.relative_to(HERE)) if path.is_relative_to(HERE) and
                                           not path.is_relative_to(root) else 'A_balance/curriculum/'+path.name)
    save_status(root,state)
    try:
        configs = {phase:phase_config(base,protocol,phase) for phase in PHASES}
        execute_phase(root,'small',configs['small'],plans['small'],state)
        state.update(phase='screening')
        state['stages']['screening']['status'] = 'running'
        save_status(root,state)
        candidates = select_candidates(root/PHASES['small'],plans['small'],configs['small'],
                                       protocol['screening']['candidate_count'])
        if len(candidates) < protocol['screening']['candidate_count']:
            state.update(status='stopped_at_screening', reason='Недостаточно различных кандидатов для проверки.')
            state['stages']['screening']['status'] = 'not_enough_candidates'
        else:
            check_code(state['code_sha256'])
            report = screen_candidates(root,candidates,configs['large'],protocol,workers)
            state['stages']['screening'].update(status=report['status'],completed=len(candidates),
                                                eligible=report['eligible'],selected=report['selected'])
            save_status(root,state)
            if report['selected'] < protocol['screening']['minimum_parents']:
                state.update(status='stopped_at_screening',reason=f'Порог прошли {report["eligible"]} геномов; '
                             f'необходимо минимум {protocol["screening"]["minimum_parents"]}. Дообучение не запускалось.')
            else:
                execute_phase(root,'large',configs['large'],plans['large'],state,root/'02_screening/parents.json')
                # Export a convenient root-level result without changing the saved genome.
                from verify import verify
                folder = root/PHASES['large']
                for name in ('best_genome.json','test_reference.npz','selection.json'):
                    shutil.copy2(folder/name,root/name)
                selection = json.loads((root/'selection.json').read_text())
                source = folder/selection['source_run']
                selection['source_run'] = str(source.relative_to(root))
                selection['external_archive_genomes_used'] = False
                write_json(root/'selection.json',selection)
                shutil.copy2(source/'activity.json',root/'activity.json')
                entries = json.loads((folder/'published_results.json').read_text())
                for entry in entries:
                    entry.update(genome=os.path.relpath(root/'best_genome.json',HERE),
                                 reference_metrics=os.path.relpath(root/'test_reference.npz',HERE),
                                 domain='curriculum',external_archive_genomes_used=False)
                write_json(root/'published_results.json',entries)
                write_json(root/'verification.json',verify(workers,root/'published_results.json'))
                state.update(status='completed',phase='finished')
        state['finished_utc'] = now()
        save_status(root,state)
        return state
    except BaseException as exc:
        state.update(status='failed',error=str(exc),finished_utc=now())
        if state['phase'] in state['stages']:state['stages'][state['phase']]['status'] = 'failed'
        save_status(root,state)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=['A'])
    parser.add_argument('--protocol',type=Path,default=DEFAULT_PROTOCOL)
    parser.add_argument('--output',type=Path,default=Path('results/A_balance/A_curriculum_20261121'))
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--plan-only',action='store_true')
    args = parser.parse_args(argv)
    return curriculum(args.output,args.protocol,args.workers,args.jobs,args.plan_only)


if __name__ == '__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--worker':worker(sys.argv[2])
    else:main()

#!/usr/bin/env python3
"""Stage-based A/B/C entry points and diagnostics of recorded computations.

Legacy configured grids remain available for recorded raw A/B inputs.
Current public chains use each experiment's src scripts and configs/stageN.json.
"""
import argparse
from copy import deepcopy
import importlib
import json
from pathlib import Path
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

from evolution import HERE, cli, profile_inputs, run_training, write_csv
from genome import file_hash, write_json

EXPERIMENTS = {'A':'A_balance', 'B':'B_balance', 'C':'C_setpoint'}
PROFILES = ()


def inputs(label):
    """Resolve a declared profile and its task-specific bank/staged runner."""
    experiment, profile = label.split(':')
    if experiment in EXPERIMENTS:
        raise ValueError(f'{experiment} uses {EXPERIMENTS[experiment]}/src/experiment.py --stage; fast/slow profiles were removed')
    folder = HERE/EXPERIMENTS[experiment]
    config, settings = profile_inputs(folder, profile)
    module = importlib.import_module(f'{folder.name}.experiment')
    return config, settings, module


def table_row(label, settings, summary):
    """Report all three banks for the SAME validation-selected individual."""
    return dict(profile=label, population=settings['population'], generations=settings['generations'],
                seed=settings['seed'], method=settings.get('method', 'joint'),
                **{k:settings[k] for k in ('initial_sigma','mutation_probability_end') if k in settings},
                selected_generation=summary['selected_generation'],
                **{f'{bank}_{key}':value for bank in ('training','validation','test')
                   for key,value in summary[bank].items()})


def suite(output, *, profiles=PROFILES, overrides=None):
    """Train all requested domains independently with full episode banks."""
    if not profiles:
        raise ValueError('Legacy profiles were retired; use A_balance, B_balance or C_setpoint/src/sweep.py --chain')
    output = Path(output).resolve()
    plan = []
    for label in profiles:
        config, settings, module = inputs(label)
        settings.update(overrides or {})
        from evolution import validate_search
        validate_search(settings)
        plan.append((label, config, settings, module))
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'suite.json', dict(initialization='configuration', archive_genomes_used=False,
        profiles=[dict(profile=label, configuration=config, training=settings)
                  for label,config,settings,_ in plan]))
    rows = []
    for label, config, settings, module in plan:
        result = run_training(config, settings, output/label.replace(':','_'), module.make_banks,
                              runner=getattr(module, 'train_experiment', None))
        rows.append(table_row(label, settings, result))
        write_csv(output/'comparison.csv', rows)
        write_json(output/'comparison.json', rows)
    return rows


def repeat(source, output, workers=None):
    """Restart a run using its recorded starting inputs, not its final winner."""
    source = Path(source).resolve()
    provenance = json.loads((source/'provenance.json').read_text())
    if provenance.get('finetuning',{}).get('method')=='joint_cubic_fine_tuning':
        from C_setpoint.src.verify import repeat as repeat_c
        return repeat_c(source,output,workers)
    if provenance.get('initialization') not in ('configuration','explicit_population_pool'):
        raise ValueError('repeat requires recorded configuration or population-pool inputs')
    for filename, key in [('genome_cfg.json','configuration_sha256'), ('training.json','training_sha256')]:
        if file_hash(source/filename) != provenance[key]:
            raise ValueError(f'Changed recorded input: {filename}')
    for filename, expected in provenance['code_sha256'].items():
        if file_hash(HERE/filename) != expected:
            raise ValueError(f'Changed code: {filename}; restore source_snapshot.zip to a separate folder first')
    config = json.loads((source/'genome_cfg.json').read_text())
    settings = json.loads((source/'training.json').read_text())
    if workers is not None:
        settings['workers'] = workers
    module = importlib.import_module(f"{config['experiment']}.src.experiment" if config['experiment'] in ('A_balance','B_balance')
                                     else f"{config['experiment']}.experiment")
    extra={}
    if provenance['initialization']=='explicit_population_pool':
        import numpy as np
        pool_source=source/'initial_pool_source.json'
        if file_hash(pool_source)!=provenance['pool_source_sha256']:
            raise ValueError('Changed initial pool provenance')
        if file_hash(source/'initial_pool.npz')!=provenance['pool_sha256']:
            raise ValueError('Changed initial pool coordinates')
        with np.load(source/'initial_pool.npz') as data:extra['initial_pool']=data['normalized']
        extra['pool_source']=pool_source
    return run_training(config, settings, output, module.make_banks,
                        runner=getattr(module, 'train_experiment', None),
                        smoke=provenance['smoke_test'], **extra)


def activity(run):
    """Replay every test case of a frozen winner and measure both spike outputs."""
    import numpy as np
    from genome import load_solution
    from model import simulate, measure_activity, DEFAULT_SETTLE_ANGLE_DEG, validate_settle_angle
    run = Path(run).resolve()
    if json.loads((run/'best_genome.json').read_text()).get('schema')=='afferent_cubic_setpoint_v1':
        from C_setpoint.src.experiment import load_solution
    genome, unit = load_solution(run/'best_genome.json')
    stage = run/('polynomial' if (run/'polynomial').exists() else 'training')
    with np.load(stage/'cases.npz') as saved:
        cases = saved['test']
    with np.load(run/'test_metrics.npz') as saved:
        expected = saved['metrics']
    if expected.ndim != 2 or expected.shape != (len(cases), expected.shape[1]) or expected.shape[1] not in (9, 13):
        raise ValueError('Expected saved K x 9 (legacy) or K x 13 episode metrics')
    width = expected.shape[1]
    physical, command = genome.decode(unit)
    duration=genome.controller.data['simulation']['duration_s']
    window=genome.controller.data['simulation'].get('fitness_window_s',2.)
    settle_angle=validate_settle_angle(genome.controller.data['simulation'].get('settle_angle_deg',DEFAULT_SETTLE_ANGLE_DEG))
    rate_limit=genome.controller.data['simulation'].get('max_firing_rate_hz')
    currents=genome.currents(command,cases)
    rows = []
    for index, case in enumerate(cases):
        # Preserve the stored SI case bit-for-bit, including any perturbation.
        # A radians -> degrees -> radians round trip can alter a spike threshold.
        metrics, trace = simulate(physical,case,genome.controller.mechanics,
                                  currents=currents[index],duration_s=duration,stride=1,
                                  fitness_window_s=window,max_firing_rate_hz=rate_limit,
                                  settle_angle_deg=settle_angle)
        replay=dict(metrics=metrics,trace=trace,duration_s=duration,fitness_window_s=window,
                    max_firing_rate_hz=rate_limit)
        np.testing.assert_allclose(replay['metrics'][:width], expected[index], atol=1e-9, rtol=1e-9)
        measured = measure_activity(replay)
        rows.append(dict(index=index, case=case.tolist(), strict_success=bool(expected[index, 5]), **measured))
    valid = [r for r in rows if r['late_spike_count'] is not None]
    report = dict(genome_sha256=file_hash(run/'best_genome.json'), used_for_selection=False,
                  settle_angle_deg=settle_angle,
                  compared_metric_columns=width, legacy_metrics=(width == 9),
                  bank='test', cases=len(rows), complete_late_windows=len(valid),
                  output_P=physical[48:52].reshape(2,2).tolist(),
                  definition='Spikes counted at every 0.1 ms sample. Both active means at least one spike each; common bins are 1 s, not coincident spikes.',
                  both_active_late_cases=sum(r['both_active_late'] for r in valid),
                  both_active_every_late_bin_cases=sum(r['both_active_every_late_bin'] for r in valid),
                  silent_late_cases=[sum(r['late_spike_count'][i]==0 for r in valid) for i in range(2)],
                  mean_late_rate_hz=[float(np.mean([r['late_rate_hz'][i] for r in valid])) if valid else None for i in range(2)],
                  episodes=rows)
    if rate_limit is not None:
        report.update(max_firing_rate_hz=rate_limit,
                      rate_limit_definition='each ISI >= 10 ms at 100 Hz; full observed episode, including transients',
                      rate_limit_observed_pass_cases=sum(r['rate_limit_observed_pass'] for r in rows),
                      rate_limit_failed_cases=sum(not r['rate_limit_observed_pass'] for r in rows),
                      max_instantaneous_rate_hz=[max((r['peak_instantaneous_rate_hz'][i] or 0.) for r in rows) for i in range(2)])
    write_json(run/'activity.json', report)
    return report


def refresh_study(root, plan, readme_marker='STUDY_RESULTS'):
    """Report completed searches; rank runs only by their saved validation fitness."""
    rows = []
    for item in plan:
        run = root/item['run']
        if not (run/'activity.json').exists():
            continue
        result = json.loads((run/'result.json').read_text())
        measured = json.loads((run/'activity.json').read_text())
        rows.append(dict(run=item['run'], mutation_probability=item['training']['mutation_probability'],
                         test_completed=result['test_completed'],
                         activity_complete_cases=measured['complete_late_windows'],
                         activity_both_each_bin=measured['both_active_every_late_bin_cases'],
                         **table_row(item['profile'], item['training'], result)))
        if result.get('max_firing_rate_hz') is not None:
            rows[-1].update(rate_limit_feasible=result['rate_limit_feasible'],
                            max_instantaneous_rate_hz=measured['max_instantaneous_rate_hz'],
                            rate_limit_failed_cases=measured['rate_limit_failed_cases'])
    write_json(root/'comparison.json', rows)
    if rows: write_csv(root/'comparison.csv', rows)
    groups = [('baseline', [r for r in rows if '/' not in r['run']], sum('/' not in p['run'] for p in plan))]
    groups += [(f'expanded_{task}', [dict(r, run=r['run'].split('/',1)[1]) for r in rows
                                     if r['run'].startswith(f'expanded_{task}/')],
                sum(p['run'].startswith(f'expanded_{task}/') for p in plan)) for task in EXPERIMENTS]
    for name, measured, expected in groups:
        write_json(root/f'{name}.json', measured)
        if measured: write_csv(root/f'{name}.csv', measured)
        if measured and name!='baseline':
            # Ties keep the first candidate in the declared plan order.
            selected = max(measured, key=lambda r:r['validation_fitness'])
            write_json(root/f'{name}_selection.json', dict(status='completed' if len(measured)==expected else 'in_progress',
                selection='maximum validation fitness; ties keep first in planned order', test_used_for_selection=False,
                completed=len(measured), expected=expected, selected=selected))
    lines=['| Run | N | G | Seed | p start → end | Initial σ | Training F; success | Validation F; success | Test F; success | Both neurons active in each late 1 s bin / completed |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        cells=[f"{row[f'{bank}_fitness']:.6f}; {row[f'{bank}_success']}/{row[f'{bank}_cases']}" for bank in ('training','validation','test')]
        end=row.get('mutation_probability_end',row['mutation_probability'])
        lines.append(f"| {row['run']} | {row['population']} | {row['generations']} | {row['seed']} | {row['mutation_probability']} → {end} | {row.get('initial_sigma',.1)} | "+' | '.join(cells)+f" | {row['activity_both_each_bin']}/{row['activity_complete_cases']} |")
    if any('rate_limit_feasible' in row for row in rows):
        lines += ['', '| Run | Rate feasible: train / validation / test | Peak instantaneous Hz: neuron 0 / 1 | Test episodes violating rate |',
                  '|---|---|---:|---:|']
        for row in rows:
            if 'rate_limit_feasible' not in row: continue
            feasible=' / '.join('yes' if row['rate_limit_feasible'][b] else 'no' for b in ('training','validation','test'))
            peak=' / '.join(f'{x:.3f}' for x in row['max_instantaneous_rate_hz'])
            lines.append(f"| {row['run']} | {feasible} | {peak} | {row['rate_limit_failed_cases']} |")
    content=f"Completed **{len(rows)}/{len(plan)}** searches, including test activity replay.\n\n"+'\n'.join(lines)
    (root/'RESULTS.md').write_text(content+'\n')
    readme=HERE/'README.md'
    if readme_marker and readme.exists():
        text=readme.read_text(); start=f'<!-- {readme_marker}_START -->'; end=f'<!-- {readme_marker}_END -->'
        if start in text and end in text:
            a=text.index(start)+len(start); b=text.index(end,a)
            readme.write_text(text[:a]+'\n'+content+'\n'+text[b:])
    return rows


def live_leaderboard(root, plan, persist=False, update_project_readmes=True):
    """Read atomic incumbent pointers; rank comparable FINAL-stage validations.

    C's table stage uses a different validation bank and is never ranked next
    to polynomial controllers. Test metrics are displayed only after the
    frozen winner has been evaluated; they never enter ranking.
    """
    root=Path(root).resolve()
    rows=[];preparatory=[];started=completed=0
    for item in plan:
        run=root/item['run'];settings=item['training']
        started+=int((run/'training.json').exists())
        done=(run/'activity.json').exists();completed+=int(done)
        stage=run/('polynomial' if settings.get('method')=='staged' else 'training')
        if not (stage/'selection.json').exists():
            table=run/'table'/'progress.json'
            if table.exists():preparatory.append(dict(run=item['run'],**json.loads(table.read_text())))
            continue
        selected=json.loads((stage/'selection.json').read_text())
        progress=json.loads((stage/'progress.json').read_text()) if (stage/'progress.json').exists() else {}
        result=json.loads((run/'result.json').read_text()) if (run/'result.json').exists() else None
        archive=stage/selected.get('genome','best_genome.json')
        row=dict(profile=item['profile'],run=item['run'],
                 status='completed' if done else ('test_activity' if result else 'running'),
                 population=settings['population'],generations=settings['generations'],
                 seed=settings['seed'],mutation_probability=settings['mutation_probability'],
                 **{k:settings[k] for k in ('initial_sigma','mutation_probability_end') if k in settings},
                 selected_generation=selected['generation'],stage=stage.name,
                 current_stage_generation=progress.get('generation',selected['generation']),
                 stage_generations=progress.get('generations',settings['generations']),
                 validation_fitness=selected['fitness'],
                 validation_success=selected.get('validation_success'),validation_cases=selected.get('validation_cases'),
                 validation_rate_feasible=selected.get('rate_limit_feasible',selected['fitness']>=0),
                 training_fitness=None,training_success=None,training_cases=None,
                 test_fitness=None,test_success=None,test_cases=None,
                 genome=str(archive.relative_to(root)),genome_sha256=selected.get('genome_sha256'))
        if result:
            for bank in ('training','validation','test'):
                for key in ('fitness','success','cases'):row[f'{bank}_{key}']=result[bank][key]
        rows.append(row)
    profiles=list(dict.fromkeys(p['profile'] for p in plan))
    def winners(candidates):
        return [max(group,key=lambda r:r['validation_fitness']) for profile in profiles
                if (group:=[r for r in candidates if r['profile']==profile])]
    leaders=winners(rows);finished=winners([r for r in rows if r['status']=='completed'])
    report=dict(expected=len(plan),started=started,completed=completed,queued=len(plan)-started,
                active=started-completed,selection='maximum validation fitness; ties retain plan order',
                test_used_for_selection=False,leaders=leaders,completed_leaders=finished,
                table_stage_runs=preparatory,runs=rows)
    def render(chosen,total,complete):
        lines=[f'Completed **{complete}/{total}** searches. Running candidates are provisional; ranking uses validation only.',
               '', '| Profile | Status | N | G budget | Best stage generation | Seed | p start → end | Initial σ | Training F; success | Validation F; success | Test F; success | Rate feasible on validation |',
               '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for row in chosen:
            banks=[]
            for bank in ('training','validation','test'):
                value=row[f'{bank}_fitness'];success=row[f'{bank}_success'];cases=row[f'{bank}_cases']
                banks.append('—' if value is None else f'{value:.6f}; {success}/{cases}')
            end=row.get('mutation_probability_end',row['mutation_probability'])
            rate='—' if row['validation_rate_feasible'] is None else str(row['validation_rate_feasible'])
            lines.append(f"| {row['profile']} | {row['status']} | {row['population']} | {row['generations']} | {row['selected_generation']} | {row['seed']} | {row['mutation_probability']} → {end} | {row.get('initial_sigma',.1)} | "+' | '.join(banks)+f" | {rate} |")
        if not chosen:lines+=['','No final-stage validation candidate is available yet.']
        for row in chosen:
            lines+=['',f"{row['profile']}: `{row['run']}`; genome `{row['genome']}`."]
        return '\n'.join(lines)
    content=render(leaders,len(plan),completed)
    report['markdown']=content
    if persist:
        write_json(root/'leaderboard.json',{k:v for k,v in report.items() if k!='markdown'})
        if rows:write_csv(root/'leaderboard.csv',rows)
        (root/'leaderboard.md').write_text(content+'\n')
        def update_readme(path,marker,text):
            if not path.exists():return
            source=path.read_text();start=f'<!-- {marker}_START -->';end=f'<!-- {marker}_END -->'
            if start in source and end in source:
                a=source.index(start)+len(start);b=source.index(end,a)
                path.write_text(source[:a]+'\n'+text+'\n'+source[b:])
        update_readme(root/'README.md','GRID_RESULTS',content)
        if not update_project_readmes:
            return report
        tasks=list(dict.fromkeys(item['profile'][0] for item in plan))
        for task in tasks:
            task_plan=[p for p in plan if p['profile'][0]==task]
            task_done=sum((root/p['run']/'activity.json').exists() for p in task_plan)
            block=render([r for r in leaders if r['profile'][0]==task],len(task_plan),task_done)
            update_readme(HERE/EXPERIMENTS[task]/'README.md',f'GRID_{task}_RESULTS',block)
            update_readme(HERE/'README.md',f'GRID_{task}_RESULTS',block)
    return report


def export_study(root, rows):
    """Publish only completed constrained-study winners; keep training inputs untouched."""
    import numpy as np
    import numba
    import shutil
    selected=[]
    for task in ('B','C'):
        selection=json.loads((root/f'expanded_{task}_selection.json').read_text())
        assert selection['status']=='completed'
        selected.append((task,'fast',root/f'expanded_{task}'/selection['selected']['run']))
        selected.append((task,'slow',root/f'{task}_slow'))
    selected.append(('C','mirror',root/'C_mirror'))
    published=[]
    for task,domain,run in selected:
        folder=HERE/EXPERIMENTS[task]
        (folder/'genomes').mkdir(exist_ok=True); (folder/'reference').mkdir(exist_ok=True)
        target=folder/'genomes'/f'{domain}.json'; reference=folder/'reference'/f'{domain}.npz'
        shutil.copy2(run/'best_genome.json',target)
        result=json.loads((run/'result.json').read_text())
        stage=run/('polynomial' if (run/'polynomial').exists() else 'training')
        with np.load(run/'test_metrics.npz') as m, np.load(stage/'cases.npz') as c:
            np.savez_compressed(reference, metrics=m['metrics'], scores=m['scores'], cases=c['test'])
        published.append(dict(experiment=task,domain=domain,genome=str(target.relative_to(HERE)),
            source=str((run/'best_genome.json').relative_to(HERE.parent)),
            validation_fitness=result['validation_fitness'],test_success=result['test_success'],test_cases=result['test_cases'],
            original_file_sha256=file_hash(target),published_file_sha256=file_hash(target),
            reference_metrics=str(reference.relative_to(HERE)),reference_metrics_sha256=file_hash(reference),
            training=dict(initialization='configuration',archive_genomes_used=False,
                          options=json.loads((run/'training.json').read_text()))))
    write_json(HERE/'published_results.json',published)
    subprocess.run([sys.executable,str(HERE/'verify.py'),'--workers',str(min(8,numba.config.NUMBA_NUM_THREADS)),
                    '--output',str(HERE/'verification.json')],check=True,cwd=HERE)


def study_specs(bc_rate100=False):
    """Return the declared, deterministic order without reading any trained genome."""
    plan=[]
    baseline=('B:slow','C:slow','C:mirror') if bc_rate100 else PROFILES
    for label in baseline:
        plan.append((label,label.replace(':','_'),dict(generations=500) if bc_rate100 else {}))
    for budget in ((200,500) if bc_rate100 else (200,500,1000)):
        for seed in (42,43):
            for probability in (.1,.3):
                for task in ('B','C'):
                    plan.append((task+':fast',f'expanded_{task}/G{budget}/N50_p{probability:g}_seed{seed}',
                                 dict(population=50,generations=budget,seed=seed,mutation_probability=probability)))
    return plan


def inclusive_range(values):
    """Expand a CLI start/stop/step triple, with an inclusive aligned stop."""
    start,stop,step=values
    if step<=0 or stop<start or (stop-start)%step:
        raise ValueError('Use START <= STOP and positive STEP dividing STOP-START exactly')
    return list(range(start,stop+1,step))


def grid_specs(experiments=('B','C'), populations=tuple(range(10,51,5)),
               generations=tuple(range(100,501,50)), seeds=(42,43), mutation_probability=.3,
               mutation_probabilities=None, initial_sigma=None, mutation_probability_end=None):
    """Fresh Cartesian grid; order is G, population, seed, probability, task."""
    probabilities=(mutation_probability,) if mutation_probabilities is None else mutation_probabilities
    axes=[experiments,populations,generations,seeds,probabilities]
    if any(not axis or len(set(axis))!=len(axis) for axis in axes):
        raise ValueError('Grid axes must be nonempty and contain distinct values')
    if any(task not in ('A','B','C') for task in experiments):
        raise ValueError('Grid experiments must be A, B or C; A requires its explicit historical configuration')
    for axis,minimum in ((populations,3),(generations,2),(seeds,0)):
        if any(isinstance(x,bool) or not isinstance(x,int) or x<minimum for x in axis):
            raise ValueError('Grid needs population >=3, generations >=2 and nonnegative integer seeds')
    if any(isinstance(p,bool) or not isinstance(p,(int,float)) or not 0<=p<=1 for p in probabilities):
        raise ValueError('Mutation probability must lie in [0,1]')
    optional={}
    if initial_sigma is not None:
        from evolution import validate_initial_sigma
        validate_initial_sigma(initial_sigma)
        optional['initial_sigma']=initial_sigma
    if mutation_probability_end is not None:
        if (isinstance(mutation_probability_end,bool) or not isinstance(mutation_probability_end,(int,float))
                or not 0<=mutation_probability_end<=min(probabilities)):
            raise ValueError('Final mutation probability must lie between zero and every initial probability')
        optional['mutation_probability_end']=mutation_probability_end
    return [(task+':fast',f'expanded_{task}/G{budget}/N{size}_p{probability:g}_seed{seed}',
             dict(population=size,generations=budget,seed=seed,mutation_probability=probability,**optional))
            for budget in generations for size in populations for seed in seeds
            for probability in probabilities for task in experiments]


def write_configured_grid_readme(root, state, config):
    """Keep the actual launch command and initialization protocol beside results."""
    import shlex
    from evolution import make_genome
    from model import fitness_parameters, FITNESS_VERSION, DEFAULT_SETTLE_ANGLE_DEG
    settings=state['runs'][0]['training'];grid=state['grid']
    initial_sigma=settings.get('initial_sigma',.1)
    historical=config.get('historical_protocol')
    final_probability=grid.get('mutation_probability_end')
    probability_note=('p постоянно в пределах запуска' if final_probability is None else
                      f'p снижается по косинусному расписанию от выбранного p_start до {final_probability}')
    fixed=[p for p in config['parameters'] if not p['mutable']]
    lines=['# Независимый sweep из конфигурации', '',
           f"План: **{state['expected']}** независимых обучений. Инициализация: `configuration`; обученные геномы не используются.",
           '', '## Команда запуска', '',
           'Запускать из `topubsrc`; нужен новый выходной каталог. Установка: `python -m pip install -r requirements-reproducible.txt`.',
           '', '```bash',shlex.join(state['command']),'```','',
           'Для повторения можно передать сохранённый здесь `genome_cfg.json` через `--config` и задать новый `--output`.',
           'Проверка плана без расчётов: та же команда с `--plan-only`. `--genome` у команды grid отсутствует.',
           '', '## Параметры и начальная популяция', '',
           f"Размеры популяции: {grid['populations']}; поколения: {grid['generations']}; seed: {grid['seeds']}; начальные вероятности мутации: {grid.get('mutation_probabilities') or [grid['mutation_probability']] }. {probability_note}.",
           f"Изменяемых координат: **{make_genome(config).size}**. Их начальные значения, границы и линейные/логарифмические шкалы берутся из `genome_cfg.json`.",
           f'Для каждого запуска PCG64 заново инициализируется его seed. Первая особь — общие значения `value` из конфигурации. Последние `max(1,M//4)` особей равномерны в нормированном пространстве [0,1]; остальные — гауссовы отклонения от центра с initial_sigma={initial_sigma} до отражения в [0,1].',
           'initial_sigma задаёт только начальную выборку. После отражения её стандартное отклонение ограничено допустимым диапазоном; физические границы генов не расширяются. Размер последующих мутаций задаётся отдельно через sigma_start/sigma_end.',
           'Точный порядок выборок: матрица M×D гауссовых отклонений, замена первой строки центром, затем замена последних строк равномерными выборками. При одинаковых M и seed исходная популяция одинакова для всех G и p; каждый поиск независим.',
           '', '| M | Центр | Гауссовы соседи | Равномерные |', '|---:|---:|---:|---:|']
    for size in grid['populations']:
        count=max(1,size//4);lines.append(f'| {size} | 1 | {size-count-1} | {count} |')
    lines+=['','Фиксированные поля исключены из мутации и скрещивания:', '', '| Поле | Значение |','|---|---:|']
    lines += [f"| `{p['name']}` | {p['value']} |" for p in fixed]
    lines+=['', 'Границы рекуррентных весов из конфигурации (строка — принимающий нейрон, столбец — передающий):',
            '', '| Поле | Начальное значение | Минимум | Максимум | Изменяемый |', '|---|---:|---:|---:|---|']
    lines += [f"| `{p['name']}` | {p['value']} | {p['minimum']} | {p['maximum']} | {p['mutable']} |"
              for p in config['parameters'] if p['name'].startswith('synapses.W.')]
    lines += ['', 'Матрица P: строка — мышца, столбец — нейрон. Границы применяются при декодировании каждой особи, включая иммигрантов и потомков.',
              '', '| Поле | Начальное значение | Минимум | Максимум (включительно) | Изменяемый |',
              '|---|---:|---:|---:|---|']
    lines += [f"| `{p['name']}` | {p['value']} | {p.get('minimum',p['value'])} | {p.get('maximum',p['value'])} | {p['mutable']} |"
              for p in config['parameters'] if p['name'].startswith('output.P.')]
    if state.get('cross_output_upper_exclusive') is not None:
        lines += ['', f"Оба перекрёстных веса удовлетворяют 0 ≤ P.0.1, P.1.0 < {state['cross_output_upper_exclusive']}. Верхняя граница в JSON — ближайшее меньшее представимое число."]
    lines += ['', f"Зеркальная симметрия исходного генома: {state.get('initial_genome_mirror_symmetric')}. "
              f"Обязательная симметрия всех особей при мутациях: {state.get('mirror_symmetry_enforced')}. "
              'Симметричный центр не означает симметричность всей случайной популяции.']
    sim=config['simulation']
    tolerance=sim.get('settle_angle_deg',DEFAULT_SETTLE_ANGLE_DEG)
    lines += ['', f'Строгий допуск по ошибке угла: ±{tolerance}°, полная ширина {2*tolerance}°. '
              'Порог скорости 0,35 рад/с, срок установления min(3, duration−fitness_window) с. '
              'Этот допуск не меняет диапазон начальных углов или 3°-масштаб позднего Gaussian reward.']
    objective=fitness_parameters(config)
    lines += ['', f"Fitness {FITNESS_VERSION}: lam={objective['lam']}, w_coact={objective['w_coact']}, w_rate={objective['w_rate']}, f_cap={objective['f_cap']} Гц, f_scale={objective['f_scale']} Гц. "
              'P2 квадратичный, насыщение при f_cap + f_scale. '
              'Штрафы измеряются в том же конечном окне, что точность. Порог средней частоты мягкий: превышение допустимо, но штрафуется. '
              'При lam=0 используется точный прежний reduction; при lam>0 действует нижняя граница −0,999, кроме sentinel < −1. '
              'Формулы и формат 13 метрик: `topubsrc/FITNESS.md`.']
    lines+=['',f"Остальные настройки GA: σ={settings['sigma_start']} → {settings['sigma_end']} по косинусному расписанию на бюджет каждого запуска; {probability_note}. Элитизм ceil(5% M), турниры по 3 особи, прежнее скрещивание и 5% вероятность равномерного иммигранта для каждого неэлитного потомка.",
            'Для поколения g: c(g) = (1 + cos(π(g−1)/(G−1)))/2; p(g) = p_end + (p_start−p_end)c(g). Поколение 1 оценивает начальную популяцию, первое размножение использует p(2). Последняя мутация использует p(G)=p_end.',
            f"Симуляция {sim['duration_s']} с, окно точности {sim.get('fitness_window_s',2.)} с. Банки train/validation/test: {sim['training_count']}/{sim['validation_count']}/{sim['test_count']}, фиксированные seed: {sim['bank_seeds']}. " + ('Ограничение ISI ≥10 мс сохранено.' if sim.get('max_firing_rate_hz')==100 else 'Жёсткий лимит ISI отключён; мягкий штраф задаётся параметрами fitness выше.'),
            f"Начальные условия: {sim['initial_conditions']}. Протокол банков: {sim.get('bank_protocol','Latin hypercube без толчков')}. Механика исправленная, коэффициент мышечного момента 1.",
            '', '## Выбор и сохранение результатов', '',
            (f"Валидация популяций на поколениях {historical['validation_generations']} в пределах бюджета и на последнем поколении. Поколение 0 — диагностический baseline, не участвует в отборе. Сохраняются все улучшения в training/best_genomes/. Отбор лучшего по линии и затем по сетке равносилен максимуму по всем историческим контрольным популяциям." if historical else
             f"Начальный кандидат проверяется на validation до поиска; затем проверяются поколение 1, каждое {settings['validation_every']}-е и последнее. Сохраняются все строгие улучшения в `training/best_genomes/`, указатель — `training/selection.json`. Равенство оставляет предыдущую особь."),
            'Между запусками выбирается максимум validation fitness; при равенстве сохраняется первый в порядке G → M → seed → p. Test и его диагностика активности не участвуют в выборе. Штрафы из конфигурации применяются на training и validation. Каждый зафиксированный победитель проходит полный test-банк и независимый повтор `activity`.',
            'Число успешных испытаний и допустимость по частоте приводятся отдельно от fitness. Лучший найденный геном может не пройти эти критерии.',
            '', 'Во время расчёта: `study.json`, `leaderboard.json/csv/md`, `comparison.json/csv` и [RESULTS.md](RESULTS.md). В каждом запуске — конфигурация, настройки, provenance, снимок исходников, начальная/конечная популяции, история, геномы и метрики.',
            'После завершения: локальные `best_genome.json`, `selection.json`, `published_results.json`, `test_reference.npz` и `verification.json`. Результаты и выбранные геномы прежних серий не перезаписываются. Вычислительные Python-файлы проверяются по SHA-256 перед каждым запуском; их изменение останавливает запуск оставшихся задач.',
            '', '```bash',f"python run.py status --output {state['output_argument']}",
            f"python verify.py --catalogue {state['output_argument']}/published_results.json --workers 8",
            '# Повтор activity одного запуска; подставьте путь выбранного запуска из selection.json:',
            f"python run.py activity --run {state['output_argument']}/{state['runs'][0]['run']}",'```',
            '', '## Текущий результат', '', '<!-- GRID_RESULTS_START -->','Ожидается первый результат валидации.','<!-- GRID_RESULTS_END -->','']
    (root/'README.md').write_text('\n'.join(lines))


def export_configured_grid(root, task):
    """Freeze the validation winner locally, including an infeasible outcome."""
    import numpy as np
    import numba
    import shutil
    import os
    from verify import verify
    selected=json.loads((root/f'expanded_{task}_selection.json').read_text())
    assert selected['status']=='completed'
    source=root/f'expanded_{task}'/selected['selected']['run']
    result=json.loads((source/'result.json').read_text())
    target=root/'best_genome.json';reference=root/'test_reference.npz'
    shutil.copy2(source/'best_genome.json',target)
    stage=source/('polynomial' if (source/'polynomial').exists() else 'training')
    with np.load(source/'test_metrics.npz') as metrics, np.load(stage/'cases.npz') as cases:
        np.savez_compressed(reference,metrics=metrics['metrics'],scores=metrics['scores'],cases=cases['test'])
    write_json(root/'selection.json',dict(**selected,source_run=str(source.relative_to(root)),
               genome_sha256=file_hash(target),result=result,training=json.loads((source/'training.json').read_text())))
    write_json(root/'published_results.json',[dict(experiment=task,domain='configured',genome=os.path.relpath(target,HERE),
               published_file_sha256=file_hash(target),reference_metrics=os.path.relpath(reference,HERE),
               reference_metrics_sha256=file_hash(reference),test_success=result['test_success'],
               **({'rate_limit_feasible':result['rate_limit_feasible']} if 'rate_limit_feasible' in result else {}),
               **{key:json.loads((source/'provenance.json').read_text())[key]
                  for key in ('initialization','archive_genomes_used')})])
    write_json(root/'verification.json',verify(min(8,numba.config.NUMBA_NUM_THREADS),root/'published_results.json'))


def export_bc_study(root, experiments=('B','C'), include_baselines=True, suffix='rate100'):
    """Export validation-feasible B/C candidates; report test failures without reselection."""
    import numpy as np
    import numba
    import shutil
    from verify import verify
    selected=[]
    for task in experiments:
        selection=json.loads((root/f'expanded_{task}_selection.json').read_text())
        assert selection['status']=='completed'
        selected.append((task,'fast',root/f'expanded_{task}'/selection['selected']['run']))
        if include_baselines: selected.append((task,'slow',root/f'{task}_slow'))
    if include_baselines and 'C' in experiments: selected.append(('C','mirror',root/'C_mirror'))
    published=[]; excluded=[]
    for task,domain,run in selected:
        result=json.loads((run/'result.json').read_text())
        if not result['rate_limit_feasible']['validation']:
            excluded.append(dict(experiment=task,domain=domain,run=str(run.relative_to(HERE)),
                                 reason='No validation-feasible genome found; candidate remains in run directory'))
            continue
        folder=HERE/EXPERIMENTS[task]
        (folder/'genomes').mkdir(exist_ok=True);(folder/'reference').mkdir(exist_ok=True)
        target=folder/'genomes'/f'{domain}_{suffix}.json';reference=folder/'reference'/f'{domain}_{suffix}.npz'
        shutil.copy2(run/'best_genome.json',target)
        stage=run/('polynomial' if (run/'polynomial').exists() else 'training')
        with np.load(run/'test_metrics.npz') as metrics, np.load(stage/'cases.npz') as cases:
            np.savez_compressed(reference,metrics=metrics['metrics'],scores=metrics['scores'],cases=cases['test'])
        published.append(dict(experiment=task,domain=domain,genome=str(target.relative_to(HERE)),
            source=str((run/'best_genome.json').relative_to(HERE.parent)),
            validation_fitness=result['validation_fitness'],test_success=result['test_success'],test_cases=result['test_cases'],
            rate_limit_feasible=result['rate_limit_feasible'],max_firing_rate_hz=100.,
            original_file_sha256=file_hash(target),published_file_sha256=file_hash(target),
            reference_metrics=str(reference.relative_to(HERE)),reference_metrics_sha256=file_hash(reference),
            training=dict(initialization='configuration',archive_genomes_used=False,
                          options=json.loads((run/'training.json').read_text()))))
    write_json(root/'published_results.json',published)
    catalogue=HERE/f'{suffix}_results.json'
    existing=json.loads(catalogue.read_text()) if catalogue.exists() else []
    replaced={(task,domain) for task,domain,_ in selected}
    write_json(catalogue,[row for row in existing if (row['experiment'],row['domain']) not in replaced]+published)
    write_json(root/'export.json',dict(exported=len(published),excluded=excluded,test_used_for_selection=False))
    verification=(verify(min(8,numba.config.NUMBA_NUM_THREADS),root/'published_results.json') if published
                  else dict(status='skipped',reason='No validation-feasible candidates',genomes=0))
    write_json(root/'verification.json',verification)
    return published


def study(output, workers=10, jobs=2, bc_rate100=False, grid=None, plan_only=False, config_path=None):
    """Run a predeclared fresh plan, with bounded parallelism and live incumbents."""
    import numpy as np
    import numba
    if jobs < 1 or workers < 1 or workers > numba.config.NUMBA_NUM_THREADS:
        raise ValueError('Positive process/worker counts within the Numba thread limit are required')
    root=Path(output).resolve()
    # Validate the entire plan before creating output files.
    if grid is not None: bc_rate100=True
    specs=grid_specs(**grid) if grid is not None else study_specs(bc_rate100)
    configured=None
    if config_path is not None:
        if grid is None or len(grid['experiments'])!=1:
            raise ValueError('--config requires a grid with exactly one experiment')
        configured=json.loads(Path(config_path).read_text())
        if configured.get('experiment')!=EXPERIMENTS[grid['experiments'][0]]:
            raise ValueError('--config experiment must match --experiments')
        specs=[(label[0]+':configured',relative,overrides) for label,relative,overrides in specs]
    historical_a = grid is not None and 'A' in grid['experiments']
    if historical_a:
        if (configured is None or list(grid['experiments']) != ['A'] or
                configured.get('historical_protocol',{}).get('selection') != 'checkpoint_populations'):
            raise ValueError('Use A_balance/src/sweep.py --stage 1|2|3; legacy A grids require an explicit raw --config')
        bc_rate100=False
    def effective_inputs(label):
        if historical_a:
            from A_balance.src import experiment as module
            return deepcopy(configured), module.load_stage(1)['training'], module
        if configured is not None and label[0] == 'B':
            from B_balance.src import experiment as module
            return deepcopy(configured), module.load_stage(1)['training'], module
        config,settings,module=inputs(label if configured is None else label[0]+':fast')
        return (config if configured is None else deepcopy(configured)),settings,module
    cross_output_limited=True
    for label,relative,overrides in specs:
        config,settings,module=effective_inputs(label)
        from evolution import validate_search, make_genome
        from model import fitness_parameters, fitness_metadata, validate_settle_angle, DEFAULT_SETTLE_ANGLE_DEG
        settings.update(overrides,workers=workers);validate_search(settings);make_genome(config)
        fitness_parameters(config)
        validate_settle_angle(config['simulation'].get('settle_angle_deg',DEFAULT_SETTLE_ANGLE_DEG))
        module.make_banks(config)
        # Describe the actual domains, including historical A configurations
        # which may either retain broad P bounds or restore P_cross < 0.1.
        cross_output_limited = cross_output_limited and all(
            0 <= (p['minimum'] if p['mutable'] else p['value']) and
            (p['maximum'] if p['mutable'] else p['value']) < .1
            for p in (config['parameters'][49],config['parameters'][50]))
        rate=config['simulation'].get('max_firing_rate_hz')
        if bc_rate100:
            if rate!=100.: raise ValueError('study-bc requires max_firing_rate_hz=100 in both B/C configurations')
            for i in (31,34,37,40):
                if (config['parameters'][i]['minimum'],config['parameters'][i]['maximum'])!=(-50,50):
                    raise ValueError('study-bc requires four II-afferent weights in [-50,50]')
            if not all(config['parameters'][i]['mutable'] for i in (17,24)):
                raise ValueError('study-bc requires mutable muscle N')
        elif rate is not None:
            raise ValueError('The historical 43-run study has no rate constraint. Use study-bc for current B/C inputs, or restore a historical source snapshot.')
    if plan_only:
        report=dict(searches=len(specs),profiles=list(dict.fromkeys(label for label,_,_ in specs)),
                    grid=grid,workers_per_process=workers,processes=jobs,
                    initialization='configuration',archive_genomes_used=False,
                    configuration_source=None if config_path is None else str(config_path),
                    cross_output_upper_exclusive=.1 if cross_output_limited else None,
                    training_performed=False,output=str(root))
        print(json.dumps(report,indent=2));return report
    root.mkdir(parents=True,exist_ok=False)
    (root/'logs').mkdir(); (root/'plan_inputs').mkdir()
    plan=[]
    def add(label, relative, overrides):
        config,settings,_=effective_inputs(label)
        settings.update(overrides,workers=workers)
        if not historical_a:
            for i in (49,50):
                p=config['parameters'][i]
                assert p['minimum']==0 and p['maximum']==float(np.nextafter(.1,0.))
                assert p['value']==0 and p['mutable']
        key=relative.replace('/','_')
        cfg=root/'plan_inputs'/f'{key}.config.json'; training=root/'plan_inputs'/f'{key}.training.json'
        write_json(cfg,config);write_json(training,settings)
        command=[sys.executable,str(HERE/'run.py'),'train',label[0],'--config',str(cfg),'--training',str(training),'--output',str(root/relative)]
        plan.append(dict(profile=label,run=relative,configuration=config,training=settings,command=command))
    for label,relative,overrides in specs: add(label,relative,overrides)
    from datetime import datetime, timezone
    marker=None if grid is not None else ('BC_RATE100_RESULTS' if bc_rate100 else 'STUDY_RESULTS')
    state=dict(study='configured_grid' if configured is not None else ('bc_grid_rate100_20261117' if grid is not None else ('bc_rate100_20261117' if bc_rate100 else 'cross_output_20261116')),
               status='running',fitness_changed=bc_rate100 if configured is None else False,neuron_dynamics_changed=False,
               max_firing_rate_hz=100. if bc_rate100 else None,
               started_utc=datetime.now(timezone.utc).isoformat(),
               cross_output_upper_exclusive=.1 if cross_output_limited else None,archive_genomes_used=False,initialization='configuration',
               coactivity_used_for_selection=False,test_activity_used_for_selection=False,
               firing_rate_used_for_selection=bc_rate100,workers_per_process=workers,processes=jobs,
               expected=len(plan),completed=0,grid=grid,runs=plan)
    objectives={item['profile']:fitness_metadata(item['configuration']) for item in plan}
    state.update(fitness_protocols=objectives,
                 fitness_changed=bc_rate100 or any(p['lam'] > 0 for p in objectives.values()),
                 coactivity_used_for_selection=any(p['lam'] * p['w_coact'] > 0 for p in objectives.values()),
                 firing_rate_used_for_selection=bc_rate100 or any(p['lam'] * p['w_rate'] > 0 for p in objectives.values()))
    if configured is not None:
        from genome import MIRROR_INDICES
        controller=make_genome(configured).controller
        write_json(root/'genome_cfg.json',configured)
        state.update(configuration_source=str(config_path),configuration_sha256=file_hash(root/'genome_cfg.json'),
                     initial_genome_mirror_symmetric=bool(np.array_equal(controller.initial_physical,controller.initial_physical[MIRROR_INDICES])),
                     mirror_symmetry_enforced=controller.mirror_symmetry,
                     code_sha256={str(p.relative_to(HERE)):file_hash(p) for p in sorted([*HERE.glob('*.py'),*HERE.glob('*/experiment.py')])},
                     output_argument=str(output))
        command=['python','run.py','grid','--experiments',*grid['experiments'],'--config',str(config_path)]
        for key,option in [('populations','--population-range'),('generations','--generation-range')]:
            axis=grid[key];step=axis[1]-axis[0] if len(axis)>1 else 1
            if key=='populations' and any(b-a!=step for a,b in zip(axis,axis[1:])):
                command += ['--populations',*map(str,axis)]
            else:command += [option,str(axis[0]),str(axis[-1]),str(step)]
        probabilities=grid.get('mutation_probabilities') or [grid['mutation_probability']]
        state['command']=command+['--seeds',*map(str,grid['seeds']),'--mutation-probabilities',*map(str,probabilities),
                                  '--jobs',str(jobs),'--workers',str(workers),'--output',str(output)]
        for key in ('initial_sigma','mutation_probability_end'):
            if grid.get(key) is not None:state['command'] += ['--'+key.replace('_','-'),str(grid[key])]
        write_configured_grid_readme(root,state,configured)
    write_json(root/'study.json',state);refresh_study(root,plan,marker)
    def update_live():
        if grid is not None:live_leaderboard(root,plan,persist=True,update_project_readmes=configured is None)
    update_live()
    def execute(item):
        if configured is not None:
            for name,digest in state['code_sha256'].items():
                if file_hash(HERE/name)!=digest:raise ValueError(f'Changed code during grid: {name}')
        run=root/item['run']; log=root/'logs'/(item['run'].replace('/','_')+'.log')
        with log.open('w') as stream:
            print('Started',item['run'],flush=True)
            subprocess.run(item['command'],cwd=HERE,stdout=stream,stderr=subprocess.STDOUT,check=True)
            subprocess.run([sys.executable,str(HERE/'run.py'),'activity','--run',str(run)],cwd=HERE,
                           stdout=stream,stderr=subprocess.STDOUT,check=True)
        return item
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures={pool.submit(execute,item) for item in plan}
        try:
            while futures:
                done,pending=wait(futures,timeout=15,return_when=FIRST_COMPLETED)
                for future in done:
                    item=future.result(); print('Completed',item['run'],flush=True)
                if done:
                    rows=refresh_study(root,plan,marker);state['completed']=len(rows);write_json(root/'study.json',state)
                update_live()
                futures=pending
        except Exception as exc:
            for future in futures:future.cancel()
            state.update(status='failed',error=str(exc));write_json(root/'study.json',state)
            raise
    rows=refresh_study(root,plan,marker)
    state.update(status='finalizing',completed=len(rows));write_json(root/'study.json',state)
    try:
        if configured is not None:export_configured_grid(root,grid['experiments'][0])
        elif grid is not None: export_bc_study(root,experiments=grid['experiments'],include_baselines=False,suffix='grid_rate100')
        elif bc_rate100: export_bc_study(root)
        else: export_study(root,rows)
    except Exception as exc:
        state.update(status='failed',error=str(exc));write_json(root/'study.json',state)
        raise
    state.update(status='completed',finished_utc=datetime.now(timezone.utc).isoformat());write_json(root/'study.json',state)
    update_live()
    write_json(root/'manifest.json',dict(sha256={str(p.relative_to(root)):file_hash(p) for p in sorted(root.rglob('*'))
                                                 if p.is_file() and p.name!='manifest.json'}))
    print('Study completed; export and verification reports saved.',flush=True)
    return rows


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'curriculum':
        from curriculum import main as curriculum_main
        return curriculum_main(argv[1:])
    # Route old experiment commands through the same parser and implementation.
    if argv and argv[0] in ('train','sweep','check','simulate'):
        if len(argv) < 2 or argv[1] not in EXPERIMENTS:
            raise SystemExit('Specify A, B or C after the command, e.g. python run.py check B --stage 1')
        command, task = argv[:2]
        if task in EXPERIMENTS:
            module = importlib.import_module(f'{EXPERIMENTS[task]}.src.experiment')
            if command == 'train' and '--stage' not in argv and '--config' in argv and '--training' in argv:
                if task=='C':
                    raise SystemExit('C uses a complete stage JSON: train C --stage N --config PATH --parent GENOME --output DIR')
                # An explicit saved raw input remains replayable. No removed
                # profile/default file is consulted by this compatibility path.
                saved_parser = argparse.ArgumentParser(description=f'Run an explicitly saved {task} input')
                for name in ('config', 'training', 'output'):
                    saved_parser.add_argument('--'+name, type=Path, required=True)
                saved_args = saved_parser.parse_args(argv[2:])
                config = json.loads(saved_args.config.read_text())
                if config['experiment'] != EXPERIMENTS[task]:
                    saved_parser.error(f'Expected a {EXPERIMENTS[task]} configuration')
                settings = json.loads(saved_args.training.read_text())
                return run_training(config, settings, saved_args.output, module.make_banks)
            if command == 'sweep':
                return importlib.import_module(f'{EXPERIMENTS[task]}.src.sweep').main(argv[2:])
            if command == 'simulate':
                return importlib.import_module(f'{EXPERIMENTS[task]}.src.figures').main(argv[2:])
            return module.main([command, *argv[2:]])
        module = importlib.import_module(f'{EXPERIMENTS[task]}.experiment')
        return cli(EXPERIMENTS[task], HERE/EXPERIMENTS[task], module.make_banks,
                   getattr(module, 'train_experiment', None), [command, *argv[2:]])
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('curriculum', help='A: small-angle sweep, medium validation gate, then fine-tuning')
    p = sub.add_parser('suite', help='Retired profiles; use the stage-based experiment scripts')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--profiles', nargs='+', choices=PROFILES, default=list(PROFILES))
    for option in ('population','generations','seed','workers'):
        p.add_argument(f'--{option}', type=int)
    p = sub.add_parser('repeat', help='Repeat a fresh search from saved inputs with unchanged code')
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int)
    p = sub.add_parser('activity', help='Measure both neurons on all tests of a frozen run; no selection')
    p.add_argument('--run', type=Path, required=True)
    p = sub.add_parser('study', help='Fresh P_cross < 0.1 sweep and seven baseline profiles; 43 searches')
    p.add_argument('--output', type=Path, default=Path('fresh_results'))
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--jobs', type=int, default=2)
    p = sub.add_parser('grid', help='Fresh grid with live checkpoints; historical A needs its explicit configuration')
    p.add_argument('--experiments',nargs='+',choices=('A','B','C'),default=['B','C'])
    population_options=p.add_mutually_exclusive_group()
    population_options.add_argument('--population-range',type=int,nargs=3,metavar=('START','STOP','STEP'),default=[10,50,5])
    population_options.add_argument('--populations',type=int,nargs='+',help='Explicit population sizes, including nonuniform historical grids')
    p.add_argument('--generation-range',type=int,nargs=3,metavar=('START','STOP','STEP'),default=[100,500,50])
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43])
    probability_options=p.add_mutually_exclusive_group()
    probability_options.add_argument('--mutation-probability',type=float,default=.3)
    probability_options.add_argument('--mutation-probabilities',type=float,nargs='+')
    p.add_argument('--mutation-probability-end',type=float,help='Final probability under cosine cooling; default: constant p')
    p.add_argument('--initial-sigma',type=float,help='Initial normalized Gaussian dispersion before reflection; default 0.1')
    p.add_argument('--config',type=Path,help='Fresh custom configuration for one experiment; save reports and winner only in this output directory')
    p.add_argument('--output',type=Path,default=Path('results/bc_grid_20261117'))
    p.add_argument('--workers',type=int,default=10)
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--plan-only',action='store_true',help='Validate the entire grid without starting training or writing files')
    p = sub.add_parser('status',help='Read live validation leaders and their hyperparameters without changing the study')
    p.add_argument('--output',type=Path,required=True,help='Study output directory containing study.json')
    p = sub.add_parser('study-bc', help='B/C: II weights +/-50, mutable N, 100 Hz ISI constraint; 19 searches up to G500')
    p.add_argument('--output', type=Path, default=Path('results/bc_rate100_20261117'))
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args(argv)
    try:
        if args.command=='grid':
            grid=dict(experiments=args.experiments,populations=args.populations or inclusive_range(args.population_range),
                      generations=inclusive_range(args.generation_range),seeds=args.seeds,
                      mutation_probability=args.mutation_probability,mutation_probabilities=args.mutation_probabilities,
                      initial_sigma=args.initial_sigma,mutation_probability_end=args.mutation_probability_end)
            return study(args.output,args.workers,args.jobs,grid=grid,plan_only=args.plan_only,config_path=args.config)
        if args.command=='status':
            state=json.loads((args.output/'study.json').read_text())
            if state.get('study') == 'A_curriculum':
                from curriculum import status
                return status(args.output)
            report=live_leaderboard(args.output,state['runs'])
            print(f"Study {state['status']}; active {report['active']}, queued {report['queued']}")
            print(report['markdown']);return report
        if args.command == 'activity':
            report=activity(args.run)
            print(json.dumps({k:v for k,v in report.items() if k!='episodes'},indent=2))
            return report
        if args.command in ('study','study-bc'):
            return study(args.output,args.workers,args.jobs,args.command=='study-bc')
        if args.command == 'repeat':
            return repeat(args.run, args.output, args.workers)
        if len(set(args.profiles)) != len(args.profiles):
            raise ValueError('Suite profiles must not repeat')
        overrides = {key:getattr(args,key) for key in ('population','generations','seed','workers')
                     if getattr(args,key) is not None}
        return suite(args.output, profiles=args.profiles, overrides=overrides)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()

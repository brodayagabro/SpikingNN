"""C's five sequential sweeps, validation-only selection, exact repeats and export.

The --chain command finishes stage 1, repeats its winner from the same parent,
then starts stage 2 from that repeated winner. --resume reuses verified completed
runs and restarts interrupted runs from their original inputs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from C_setpoint.src.experiment import (ROOT, GENOMES, STAGES, load_stage, read, exact_center,
    source_hashes, verify_sources, evaluate, make_genome, load_solution)
from evolution import validate_search, write_csv
from genome import file_hash, write_json


def utc():
    return datetime.now(timezone.utc).isoformat()


def grid(spec, workers=None):
    """Independent searches in generation/population order; never shared RNG state."""
    rows=[]
    for key in ('populations','generations'):
        axis=spec['sweep'][key]
        if not axis or len(set(axis))!=len(axis) or any(type(v) is not int for v in axis):
            raise ValueError(f'sweep.{key} must contain distinct integers')
    for generations in spec['sweep']['generations']:
        for population in spec['sweep']['populations']:
            settings=deepcopy(spec['training']);settings.update(population=population,generations=generations)
            if workers is not None:settings['workers']=workers
            validate_search(settings)
            rows.append(dict(run=f'G{generations}/N{population}',settings=settings))
    return rows


def select(rows):
    """First maximum of validation fitness in the declared grid order."""
    return max(rows,key=lambda row:row['validation_fitness'])


def run_row(root,item):
    result=read(root/item['run']/'result.json');settings=item['settings']
    return dict(run=item['run'],population=settings['population'],generations=settings['generations'],
        selected_generation=result['selected_generation'],
        **{f'{bank}_{key}':result[bank][key] for bank in ('training','validation','test')
           for key in ('fitness','success','cases')})


def sweep(spec,output,parent=None,jobs=4,workers=None,plan_only=False,resume=False):
    if jobs<1:raise ValueError('jobs must be positive')
    parent=Path(parent or ROOT/'genomes'/GENOMES[0]).resolve()
    if spec['stage']>1 and parent==ROOT/'genomes'/GENOMES[0]:
        raise ValueError("Later stages require the preceding stage's --parent")
    exact_center(make_genome(spec['configuration']),load_solution(parent))
    plan=grid(spec,workers)
    if plan_only:
        result=dict(stage=spec['stage'],searches=len(plan),jobs=jobs,runs=plan)
        print(json.dumps(result,indent=2));return result
    root=Path(output).resolve()
    hashes=source_hashes()
    if resume and root.exists():
        recorded=read(root/'plan.json');verify_sources(recorded['sources'])
        if recorded['runs']!=plan or recorded['parent_sha256']!=file_hash(parent):
            raise ValueError('Resume inputs differ from the saved grid/parent')
        if read(root/'stage.json')['configuration']!=spec['configuration']:
            raise ValueError('Resume configuration differs')
        spec=read(root/'stage.json')
    else:
        root.mkdir(parents=True,exist_ok=False);(root/'logs').mkdir()
        write_json(root/'stage.json',spec)
        shutil.copy2(parent,root/'parent_genome.json')
        write_json(root/'plan.json',dict(stage=spec['stage'],runs=plan,jobs=jobs,
            parent_sha256=file_hash(parent),sources=hashes,
            selection='maximum validation fitness; stable grid order; tests excluded'))
    parent=root/'parent_genome.json'
    completed={}
    for index,item in enumerate(plan):
        run=root/item['run']
        if (run/'result.json').exists() and read(run/'result.json').get('status')=='completed':
            provenance=read(run/'provenance.json');verify_sources(provenance['supplemental_code_sha256'])
            if (read(run/'training.json')!=item['settings'] or
                read(run/'genome_cfg.json')!=spec['configuration'] or
                file_hash(run/'parent_genome.json')!=file_hash(parent)):
                raise ValueError(f'Completed run inputs changed: {run}')
            completed[index]=run_row(root,item)
        elif run.exists():
            interrupted=root/'interrupted'/f'{index:03d}_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")}'
            interrupted.parent.mkdir(exist_ok=True);shutil.move(str(run),str(interrupted))
    state=dict(status='running',completed=len(completed),total=len(plan),started_utc=utc())
    write_json(root/'status.json',state)

    def launch(index,item):
        verify_sources(hashes)
        settings=item['settings']
        command=[sys.executable,str(ROOT/'src/experiment.py'),'train','--stage',str(spec['stage']),
            '--config',str(root/'stage.json'),'--population',str(settings['population']),
            '--generations',str(settings['generations']),'--workers',str(settings['workers']),
            '--parent',str(parent),'--output',str(root/item['run'])]
        env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
            OMP_NUM_THREADS=str(settings['workers']),NUMBA_NUM_THREADS=str(settings['workers']))
        with (root/'logs'/f'{index:03d}.log').open('w') as log:
            subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        verify_sources(hashes)
        return run_row(root,item)

    try:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures={pool.submit(launch,i,item):i for i,item in enumerate(plan) if i not in completed}
            for future in as_completed(futures):
                try:
                    completed[futures[future]]=future.result()
                except BaseException:
                    for pending in futures:pending.cancel()
                    raise
                rows=[completed[i] for i in sorted(completed)]
                write_csv(root/'summary.csv',rows)
                state.update(completed=len(rows),best_so_far=select(rows),updated_utc=utc())
                write_json(root/'status.json',state)
                print(f'Stage {spec["stage"]}: completed {len(rows)}/{len(plan)}',flush=True)
        rows=[completed[i] for i in sorted(completed)];write_csv(root/'summary.csv',rows)
        winner=select(rows);shutil.copy2(root/winner['run']/'best_genome.json',root/'best_genome.json')
        state.update(status='completed',selected=winner,completed=len(rows),test_used_for_selection=False,finished_utc=utc())
    except BaseException as error:
        state.update(status='failed',error=repr(error));raise
    finally:
        write_json(root/'status.json',state)
    return state


def report_text(state):
    lines=[f'Chain status: **{state["status"]}**.', '',
        'Each stage winner is selected by validation fitness only. Reproduction means',
        'a complete training run from the same parent with the same seed, M and G.', '',
        '| Stage | M × G | Train fitness; success | Validation fitness; success | Test fitness; success | Test F/E rates, Hz | Reproduction |',
        '|---|---:|---|---|---|---|---|']
    for row in state['stages']:
        s=row['selected'];e=row['evaluation']['banks'];a=row['repeat']
        bank=lambda key:f'{e[key]["fitness"]:.6f}; {e[key]["success"]}/{e[key]["cases"]}'
        rates=e['test']['mean_late_rate_hz']
        lines.append(f'| ±{10*row["stage"]}° | {s["population"]} × {s["generations"]} | '
            f'{bank("training")} | {bank("validation")} | {bank("test")} | {rates[0]:.2f} / {rates[1]:.2f} | '
            f'{a["exact_genomes"]} genomes, {a["exact_arrays"]} arrays matched |')
    if not state['stages']:lines.append('| No completed stages yet | — | — | — | — | — | — |')
    for row in state['stages']:
        stage=row['stage'];b=row['baseline']['banks'];e=row['evaluation']['banks'];s=row['selected']
        lines += ['', f'Stage {stage}: `genomes/{GENOMES[stage]}`; selected run `G{s["generations"]}/N{s["population"]}`.',
            f'Parent on the same test bank: fitness={b["test"]["fitness"]:.6f}, success {b["test"]["success"]}/{b["test"]["cases"]}. '
            f'After training: fitness={e["test"]["fitness"]:.6f}, success {e["test"]["success"]}/{e["test"]["cases"]}.',
            f'Late-window RMSE: {b["test"]["mean_late_rmse_deg"]:.4f}° → {e["test"]["mean_late_rmse_deg"]:.4f}°. '
            f'Both neurons are active in the late window in {e["test"]["both_active_late_cases"]}/{e["test"]["cases"]} test episodes.', '',
            f'![Stage {stage} dynamics](figures/stage{stage}.png)']
    if state['status']=='completed':lines += ['', '![Learning curves for all five stages](figures/learning.png)']
    if state.get('full_chain_repeat'):
        lines += ['', 'Full five-stage replay in an isolated minimal copy: **passed**. All genomes and numerical arrays matched; each parent was produced again by the preceding stage.']
    return '\n'.join(lines)


def publish_stage(stage,run,entry):
    from C_setpoint.src.verify import reference
    spec=load_stage(stage)
    spec['training']=read(run/'training.json')
    spec['selection']=dict(status='completed',criterion='maximum validation fitness',
        run=entry['selected']['run'],repeat_passed=True,test_used_for_selection=False)
    spec['reference']=reference(run)
    shutil.copy2(run/'best_genome.json',ROOT/'genomes'/GENOMES[stage])
    write_json(ROOT/'configs'/f'stage{stage}.json',spec)


def publish_readme(state):
    path=ROOT/'README.md';text=path.read_text()
    start,end='<!-- RESULTS_START -->','<!-- RESULTS_END -->'
    if text.count(start)!=1 or text.count(end)!=1:raise ValueError('README results markers missing')
    prefix=text.split(start)[0];suffix=text.split(end)[1]
    path.write_text(prefix+start+'\n'+report_text(state)+'\n'+end+suffix)


def chain(output,parent=None,jobs=4,workers=4,publish=False,resume=False,plan_only=False):
    from C_setpoint.src.verify import repeat,compare,replay_chain
    from C_setpoint.src.figures import dynamics,learning
    parent=Path(parent or ROOT/'genomes'/GENOMES[0]).resolve()
    specs=[load_stage(stage) for stage in STAGES]
    if plan_only:
        result=dict(stages=[dict(stage=s['stage'],searches=len(grid(s,workers))) for s in specs],
            order=[action+str(10*s) for s in STAGES for action in ('sweep','repeat')]+['isolated_full_chain_repeat'],jobs=jobs,workers=workers)
        print(json.dumps(result,indent=2));return result
    root=Path(output).resolve();hashes=source_hashes()
    if resume and root.exists():
        saved=read(root/'plan.json');verify_sources(saved['sources'])
        if saved['parent_sha256']!=file_hash(parent) or saved['workers']!=workers:
            raise ValueError('Resume parent/worker settings differ')
        specs=[read(root/f'input_stage{s}.json') for s in STAGES]
        state=read(root/'status.json');state.update(status='running',stages=[])
    else:
        root.mkdir(parents=True,exist_ok=False)
        shutil.copy2(parent,root/'parent_genome.json')
        for spec in specs:write_json(root/f'input_stage{spec["stage"]}.json',spec)
        write_json(root/'plan.json',dict(sources=hashes,parent_sha256=file_hash(parent),jobs=jobs,workers=workers))
        state=dict(status='running',started_utc=utc(),stages=[],active_stage=1,active_action='baseline')
    parent=root/'parent_genome.json'
    def save():
        write_json(root/'status.json',state)
        if publish:publish_readme(state)
    save()
    try:
        for spec in specs:
            stage=spec['stage'];folder=root/f'stage{stage}';folder.mkdir(exist_ok=True)
            state.update(active_stage=stage,active_action='baseline');save()
            baseline=evaluate(spec,parent,workers);write_json(folder/'parent_evaluation.json',baseline)
            state['active_action']='sweep';save()
            selected=sweep(spec,folder/'sweep',parent,jobs,workers,resume=resume)['selected']
            selected_run=folder/'sweep'/selected['run']
            state['active_action']='repeat';save()
            if resume and (folder/'repeat/result.json').exists():
                audit=compare(selected_run,folder/'repeat')
            else:
                if (folder/'repeat').exists():
                    shutil.move(str(folder/'repeat'),str(folder/f'interrupted_repeat_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")}'))
                audit=repeat(selected_run,folder/'repeat',workers)
            write_json(folder/'repeat/reproducibility.json',audit)
            parent=folder/'repeat/best_genome.json'
            evaluation=evaluate(spec,parent,workers);write_json(folder/'evaluation.json',evaluation)
            entry=dict(stage=stage,selected=selected,repeat=audit,baseline=baseline,evaluation=evaluation)
            # Export only after the complete repeat succeeds.
            if publish:publish_stage(stage,folder/'repeat',entry)
            figures=ROOT/'figures' if publish else root/'figures'
            details=dynamics(stage,parent,figures)
            manifest=read(figures/'manifest.json') if (figures/'manifest.json').exists() else []
            manifest=[r for r in manifest if r['stage']!=stage]+[details]
            write_json(figures/'manifest.json',sorted(manifest,key=lambda r:r['stage']))
            state['stages'].append(entry);save()
            verify_sources(hashes)
        learning(root,ROOT/'figures' if publish else root/'figures')
        state.update(status='validating_chain',active_stage=None,active_action='isolated_full_chain_repeat');save()
        full_audit=replay_chain(root,root/'full_repeat',workers=workers,resume=resume)
        state.update(status='completed',active_stage=None,active_action=None,
                     full_chain_repeat=full_audit,finished_utc=utc());save()
        write_json(root/'reproducibility.json',dict(status='passed',stages=[r['repeat'] for r in state['stages']],
            parents_are_fresh_predecessors=True,full_chain_repeat=full_audit))
    except BaseException as error:
        state.update(status='failed',error=repr(error));save();raise
    return state


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--stage',type=int,choices=STAGES)
    group.add_argument('--chain',action='store_true')
    parser.add_argument('--config',type=Path)
    parser.add_argument('--parent',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--plan-only',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--publish',action='store_true',help='After exact repeats, update C configs/genomes/figures/README')
    args=parser.parse_args(argv)
    if args.chain:
        if args.config:parser.error('--config applies to an individual stage')
        return chain(args.output,args.parent,args.jobs,args.workers,args.publish,args.resume,args.plan_only)
    if args.publish:parser.error('--publish requires --chain so each winner is repeated before export')
    return sweep(load_stage(args.stage,args.config),args.output,args.parent,args.jobs,args.workers,args.plan_only,args.resume)


if __name__=='__main__':
    main()

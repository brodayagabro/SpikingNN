"""Three independent D transfer chains: A/B/C -> sine amplitudes 10..50 deg."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import time
from threading import Lock
import numpy as np
from .experiment import ROOT,read,load_inputs,Evaluator,source_hashes
from .evolution import initial_population
from .fitness import fitness_parameters
from .genome import file_hash,write_json,load_solution
from .trajectory import trajectory_banks,replay
from .sweep import sweep,grid

BRANCHES=('A','B','C')
AMPLITUDES=(10,20,30,40,50)
PLOT_LOCK=Lock()


def now():return datetime.now(timezone.utc).isoformat()


def config_path(branch,stage):return ROOT/'configs'/f'from_{branch}'/f'stage{stage}.json'


def plan(branches):
    rows=[]
    for branch in branches:
        for stage,amplitude in enumerate(AMPLITUDES,1):
            path=config_path(branch,stage);spec=read(path);banks=trajectory_banks(spec['banks'])
            if spec['branch']!=branch or spec['stage']!=stage or spec['banks']['amplitude_deg']!=amplitude:
                raise ValueError('Chain stage/branch/amplitude mismatch')
            rows.append(dict(branch=branch,stage=stage,amplitude_deg=amplitude,
                configuration=str(path.relative_to(ROOT)),configuration_sha256=file_hash(path),
                searches=len(grid(spec)),grid=grid(spec),frequencies_hz=spec['banks']['frequencies_hz'],
                bank_sizes={k:len(v) for k,v in banks.items()},
                durations_s=sorted(set(s['duration_s'] for s in banks['training']))))
    return dict(branches=list(branches),stages=rows,total_searches=sum(r['searches'] for r in rows),
        winner_repeats=len(rows),sources=source_hashes(),
        initial_parents={b:file_hash(ROOT/'genomes'/f'from_{b}'/'00_initial_D.json') for b in branches})


def stage_figure(run,output,branch,stage):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg,p,c,tau,_=load_solution(run/'best_genome.json');banks=read(run/'banks.json')
    cases=banks['test'];indices=[];seen=set()
    for i,spec in enumerate(cases):
        frequency=1/spec['period_s']
        if frequency not in seen:indices.append(i);seen.add(frequency)
    fig,axes=plt.subplots(len(indices),2,figsize=(12,2.5*len(indices)),layout='constrained',squeeze=False)
    with np.load(run/'test_metrics.npz') as saved:expected=saved['metrics']
    for row,index in enumerate(indices):
        spec=cases[index];result=replay(p,c,cfg.mechanics,spec,tau_s=tau,stride=50,activity=True)
        np.testing.assert_array_equal(result['metrics'],expected[index])
        trace,ref=result['trace'],result['reference'];t=trace[:,0]
        axes[row,0].plot(t,np.rad2deg(ref[:,0]),'k--',lw=.9,label='Target')
        axes[row,0].plot(t,np.rad2deg(trace[:,1]),lw=.8,label='Limb')
        axes[row,0].axvline(spec['scoring_start_s'],color='grey',lw=.7)
        axes[row,0].set(title=f"{1/spec['period_s']:g} Hz; test case {index}; success={int(expected[index,5])}",xlabel='Time, s',ylabel='Angle, deg')
        axes[row,1].plot(np.rad2deg(trace[:,1]-ref[:,0]),trace[:,2]-ref[:,1],lw=.8)
        axes[row,1].set(xlabel='Angle error, deg',ylabel='Velocity error, rad/s')
        for ax in axes[row]:ax.grid(alpha=.2)
    axes[0,0].legend();fig.suptitle(f'D from {branch}, amplitude +/-{AMPLITUDES[stage-1]} deg')
    output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(output,dpi=130);plt.close(fig)
    write_json(output.with_suffix('.json'),dict(genome_sha256=file_hash(run/'best_genome.json'),
        test_indices=indices,selection='first test replicate of each frequency; no success filtering',
        trace_metrics_exact=True))


def learning_figure(root,output,branch):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for stage in range(1,6):
        folder=root/f'stage{stage}'/'repeat'/'training'
        if not folder.exists():continue
        for ax,name,key in [(axes[0],'history.csv','best_fitness'),
                            (axes[1],'validation_history.csv','best_validation_fitness')]:
            with (folder/name).open() as stream:rows=list(csv.DictReader(stream))
            ax.plot([int(r['generation']) for r in rows],[float(r[key]) for r in rows],label=f'+/-{AMPLITUDES[stage-1]} deg')
    for ax,title in zip(axes,['Best training score','Best validation score at checkpoint']):
        ax.set(title=title,xlabel='Generation',ylabel='Fitness');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle(f'D from {branch}; banks differ by amplitude')
    fig.savefig(output,dpi=140);plt.close(fig)


def write_branch_report(output,state):
    branch=state['branch']
    text=f'# D from {branch}: sequential trajectory training\n\n'
    text+='Selected by validation, then repeated exactly; test does not select.\n\n'
    text+='| Amplitude | M × G | Selected generation | Train fitness | Validation fitness | Test fitness | Test successes | Test F/E Hz |\n'
    text+='|---|---|---|---|---|---|---|---|\n'
    for row in state['stages']:
        s=row['selected'];b=row['banks'];test=b['test']
        result=read(output/f"stage{row['stage']}/repeat/result.json")
        text+=f"| ±{row['amplitude_deg']}° | {s['population']} × {s['generations']} | {result['selected_generation']} | {b['training']['fitness']:.6f} | {b['validation']['fitness']:.6f} | {test['fitness']:.6f} | {test['successes']}/{test['count']} | {test['mean_rate_hz'][0]:.2f}/{test['mean_rate_hz'][1]:.2f} |\n"
    text+='\nRun commands below from SetAngleCont2026. Use a new output directory.\n\n'
    for row in state['stages']:
        stage=row['stage'];s=row['selected']
        parent=f'genomes/from_{branch}/00_initial_D.json' if stage==1 else f'genomes/from_{branch}/{stage-1:02d}_amplitude{AMPLITUDES[stage-2]}.json'
        text+=f"```bash\npython -m src.experiment train --config configs/from_{branch}/stage{stage}.json \\\n  --genome {parent} --population {s['population']} --generations {s['generations']} \\\n  --workers 4 --output results/manual_from_{branch}_stage{stage}\n```\n\n"
    (output/'README.md').write_text(text)


def branch_run(branch,output,*,jobs,workers,resume,publish):
    output.mkdir(parents=True,exist_ok=True)
    state=dict(branch=branch,status='running',started_utc=now(),stages=[],active_stage=None)
    parent=ROOT/'genomes'/f'from_{branch}'/'00_initial_D.json'
    try:
        for stage,amplitude in enumerate(AMPLITUDES,1):
            state['active_stage']=stage;write_json(output/'status.json',state)
            root=output/f'stage{stage}'
            result=sweep(config_path(branch,stage),root,parent,jobs,workers,resume=resume)
            if result['status']!='completed' or result['repeat']['status']!='passed':
                raise ValueError('Stage repeat failed; refusing to transfer this parent')
            chosen=read(root/'repeat/result.json')
            parent=root/'best_genome.json'
            record=dict(stage=stage,amplitude_deg=amplitude,selected=result['selected'],
                repeat=result['repeat'],banks=chosen['banks'],genome_sha256=file_hash(parent),
                genome=str(parent.relative_to(output)),test_used_for_selection=False)
            if publish:
                dest=ROOT/'genomes'/f'from_{branch}'/f'{stage:02d}_amplitude{amplitude}.json'
                shutil.copy2(parent,dest)
                record['published']=str(dest.relative_to(ROOT))
                with PLOT_LOCK:
                    stage_figure(root/'repeat',ROOT/'figures'/f'from_{branch}'/f'stage{stage}.png',branch,stage)
                    learning_figure(output,ROOT/'figures'/f'from_{branch}'/'learning.png',branch)
            state['stages'].append(record);write_json(output/'status.json',state)
            if publish:
                write_json(ROOT/'configs'/f'from_{branch}'/'selected.json',dict(branch=branch,
                    source_study=str(output),stages=state['stages']))
                write_branch_report(output,state)
        state.update(status='completed',active_stage=None,finished_utc=now())
    except BaseException as exc:
        state.update(status='failed',error=repr(exc),finished_utc=now());raise
    finally:write_json(output/'status.json',state)
    return state


def progress(output):
    output=Path(output).resolve();state=read(output/'status.json');rows=[];done=0
    for branch in state['branches']:
        path=output/f'from_{branch}'/'status.json'
        if not path.exists():rows.append(dict(branch=branch,status='pending'));continue
        item=read(path);active=item.get('active_stage');row=dict(branch=branch,status=item['status'],
            completed_stages=len(item['stages']),active_stage=active,completed_searches=0)
        for stage in range(1,6):
            folder=output/f'from_{branch}'/f'stage{stage}'
            if (folder/'status.json').exists():
                current=read(folder/'status.json');row['completed_searches']+=current['completed']
                if stage==active:
                    row.update(amplitude_deg=AMPLITUDES[stage-1],stage_status=current['status'],
                               stage_completed=current['completed'],stage_total=current['total'])
                    running=[]
                    for p in folder.glob('G*/N*/training/progress.json'):
                        if not (p.parents[1]/'result.json').exists():running.append(dict(run=str(p.parents[1].relative_to(folder)),**read(p)))
                    row['running']=running
        done+=row['completed_searches'];rows.append(row)
    return dict(status=state['status'],pid=state['pid'],completed_searches=done,
        total_searches=state['total_searches'],branches=rows,started_utc=state['started_utc'])


def run(output,branches,*,jobs=1,workers=4,resume=False,publish=False):
    output=Path(output).resolve()
    if output.exists() and not resume:raise FileExistsError(output)
    output.mkdir(parents=True,exist_ok=True)
    with (output/'run.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('This study is already running')
        inputs=plan(branches)
        if resume:
            if read(output/'plan.json')!=inputs:raise ValueError('Sources, parents or configurations changed')
        else:write_json(output/'plan.json',inputs)
        state=dict(status='running',pid=os.getpid(),started_utc=now(),branches=list(branches),
            total_searches=inputs['total_searches'],jobs_per_branch=jobs,workers_per_training=workers,
            parallel_branches=len(branches),finished_branches={},errors={})
        write_json(output/'status.json',state)
        with ThreadPoolExecutor(len(branches)) as pool:
            tasks={pool.submit(branch_run,b,output/f'from_{b}',jobs=jobs,workers=workers,
                               resume=resume,publish=publish):b for b in branches}
            for task in as_completed(tasks):
                branch=tasks[task]
                try:
                    value=task.result();state['finished_branches'][branch]=value['status']
                except BaseException as exc:state['errors'][branch]=repr(exc)
                write_json(output/'status.json',state)
        state.update(status='failed' if state['errors'] else 'completed',finished_utc=now())
        write_json(output/'status.json',state)
        if state['errors']:raise RuntimeError(state['errors'])
    return state


def benchmark(output,branches,workers=4):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    result=dict(workers=workers,branches={},note='Measured at amplitude 10 only; later populations and amplitudes may differ')
    for branch in branches:
        spec,path,genome,center,tau=load_inputs(config_path(branch,1))
        banks=trajectory_banks(spec['banks']);fit=fitness_parameters(spec)
        population=initial_population(center,30,np.random.default_rng(42))
        with Evaluator(genome,banks,workers,fit) as evaluator:
            evaluator.evaluate(np.tile(center,(workers,1)),'training',tau)
            timings={}
            for key,values in [('parent',np.tile(center,(30,1))),('initial_mixture',population)]:
                begin=time.monotonic();scores,metrics=evaluator.evaluate(values,'training',tau)
                elapsed=time.monotonic()-begin
                timings[key]=dict(seconds=elapsed,seconds_per_genome=elapsed/30,
                    mean_training_fitness=float(scores.mean()))
        candidates=sum(n*g for n in spec['sweep']['populations'] for g in spec['sweep']['generations'])*5
        result['branches'][branch]=dict(timings=timings,candidate_evaluations=candidates,
            rough_hours={k:v['seconds_per_genome']*candidates*1.08/3600 for k,v in timings.items()})
        write_json(output/'benchmark.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('plan','run','status','benchmark'))
    parser.add_argument('--branch',choices=(*BRANCHES,'all'),default='all')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--jobs',type=int,default=1);parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--resume',action='store_true');parser.add_argument('--publish',action='store_true')
    args=parser.parse_args(argv);branches=BRANCHES if args.branch=='all' else (args.branch,)
    if min(args.jobs,args.workers)<1:parser.error('Use positive jobs/workers')
    if args.command=='plan':result=plan(branches)
    else:
        if args.output is None:parser.error('--output is required')
        if args.command=='status':result=progress(args.output)
        elif args.command=='benchmark':result=benchmark(args.output,branches,args.workers)
        else:result=run(args.output,branches,jobs=args.jobs,workers=args.workers,resume=args.resume,publish=args.publish)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result


if __name__=='__main__':main()

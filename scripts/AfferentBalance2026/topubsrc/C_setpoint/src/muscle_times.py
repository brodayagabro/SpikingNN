"""C follow-up: optimize only four muscle times; all other genes stay frozen.

The GA sees four linear coordinates. Exported genomes use the existing portable
C format, including the eight original command coordinates for ordinary replay.
The completed five-stage chain and its scientific sources are not modified.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import csv
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import zipfile

import numba
import numpy as np

SOURCE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SOURCE))
from C_setpoint.src import experiment as exp
from C_setpoint.src.sweep import grid, select, run_row, utc
from C_setpoint.src.verify import compare
from evolution import train_phase, finish_run, validate_search, write_csv
from genome import file_hash, write_json
from model import fitness_metadata, MODEL, simulate
from progress import ProgressBar, generation_progress

ROOT = exp.ROOT
TIME_INDICES = np.array([19, 20, 26, 27])
FROZEN_INDICES = np.setdiff1d(np.arange(52), TIME_INDICES)
DEFAULT_CONFIG = ROOT/'configs/muscle_times.json'
PUBLISHED_GENOME = ROOT/'genomes/07_muscle_times.json'


def make_spec(parent):
    """Freeze the parent's exact physical values and cubic coordinates."""
    old, unit = exp.load_solution(parent)
    physical, _ = old.decode(unit)
    config = deepcopy(old.controller.data)
    for i, field in enumerate(config['parameters']):
        field['value'] = float(physical[i])
        field['mutable'] = bool(i in TIME_INDICES)
        if field['mutable']:
            field.update(minimum=50., maximum=250., scale='linear')
        else:
            field.update(minimum=float(physical[i]), maximum=float(physical[i]))
    config['description'] = 'C follow-up: four muscle times only, all other physical genes and commands frozen.'
    return dict(study='C_muscle_times_only_v1', stage=5, configuration=config,
                fixed_command_normalized=unit[-8:].tolist(),
                source_parent=dict(file=Path(parent).name, sha256=file_hash(parent)),
                training=dict(population=10, generations=500, seed=42, mutation_probability=.3,
                              sigma_start=.20, sigma_end=.015, validation_every=20, workers=4, initial_sigma=.1),
                sweep=dict(populations=list(range(10,51,5)), generations=list(range(100,501,50))))


class MuscleTimesGenome:
    """Expose ONLY tau_c(F), tau_1(F), tau_c(E), tau_1(E) to the optimizer."""
    kind = 'polynomial'

    def __init__(self, spec):
        if spec['study'] != 'C_muscle_times_only_v1':
            raise ValueError('Unknown muscle-times study')
        self.spec = spec
        self.full = exp.CubicGenome(spec['configuration'])
        self.controller = self.full.controller
        self.names = self.full.names
        self.size = 4
        if not np.array_equal(self.controller.free, TIME_INDICES):
            raise ValueError('Only four muscle time constants may be mutable')
        for i in TIME_INDICES:
            field = self.controller.data['parameters'][i]
            if (field['minimum'],field['maximum'],field['scale']) != (50.,250.,'linear'):
                raise ValueError('Muscle times require a linear 50..250 ms domain')
        self.command_unit = np.asarray(spec['fixed_command_normalized'], dtype=float)
        if self.command_unit.shape != (8,):
            raise ValueError('Expected eight fixed command coordinates')
        self.center = self.controller.initial()
        _, self.command = self.full.decode(np.r_[self.center, self.command_unit])

    def decode(self, unit):
        return self.controller.decode(unit), self.command.copy()

    def currents(self, command, cases):
        return self.full.currents(command, cases)

    def save(self, path, unit, **metadata):
        self.decode(unit)  # Validate the four search coordinates before exporting.
        payload = self.full.payload(np.r_[unit, self.command_unit], **metadata)
        for field in payload['parameters'][52:]:
            field.update(mutable=False, minimum=field['value'], maximum=field['value'])
        payload['metadata']['muscle_times_only'] = dict(
            source_parent_sha256=self.spec['source_parent']['sha256'],
            search_coordinates=4, search_names=[self.names[i] for i in TIME_INDICES],
            fixed_physical_indices=FROZEN_INDICES.tolist(), fixed_command_coordinates=True,
            bounds_ms=[50.,250.], scale='linear',
            training={k:v for k,v in self.spec['training'].items() if k!='workers'})
        write_json(path, payload)


def validate_parent(spec, parent):
    """Reject drift of any frozen value, banks or fitness before launching work."""
    expected = make_spec(parent)
    for key in ('study','stage','configuration','fixed_command_normalized','source_parent'):
        # The filename is descriptive; copied parent files may have another name.
        if key == 'source_parent':
            if spec[key]['sha256'] != expected[key]['sha256']:
                raise ValueError('Source parent checksum differs')
        elif spec[key] != expected[key]:
            raise ValueError(f'Frozen parent/protocol differs: {key}')
    genome = MuscleTimesGenome(spec)
    old, unit = exp.load_solution(parent)
    for a,b in zip(genome.decode(genome.center), old.decode(unit)):
        if a.tobytes() != b.tobytes():
            raise AssertionError('Initial physical genes/commands changed during conversion')
    return genome


def source_hashes():
    return {**exp.source_hashes(), 'progress.py':file_hash(SOURCE/'progress.py')}


def train(spec, output, parent, *, progress=True):
    genome = validate_parent(spec, parent)
    settings = spec['training']; validate_search(settings)
    banks = exp.make_banks(spec['configuration'])
    hashes = source_hashes()
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=False)
    for name, data in [('stage.json',spec), ('genome_cfg.json',spec['configuration']), ('training.json',settings)]:
        write_json(output/name, data)
    shutil.copy2(parent, output/'parent_genome.json')
    provenance = dict(study=spec['study'], model=MODEL, python=platform.python_version(),
                      platform=platform.platform(), argv=sys.argv,
                      libraries={k:version(k) for k in ('numpy','numba','scipy','llvmlite')},
                      source_parent_sha256=file_hash(parent), supplemental_code_sha256=hashes,
                      configuration_sha256=file_hash(output/'genome_cfg.json'),
                      training_sha256=file_hash(output/'training.json'), stage_sha256=file_hash(output/'stage.json'),
                      fitness_version=fitness_metadata(spec['configuration'])['fitness_version'],
                      fitness_protocol=fitness_metadata(spec['configuration']), search_coordinates=4)
    write_json(output/'provenance.json', provenance)
    with zipfile.ZipFile(output/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for name in hashes: archive.write(SOURCE/name,name)
        archive.write(output/'stage.json','C_setpoint/configs/muscle_times.json')
        archive.write(parent,'C_setpoint/genomes/'+spec['source_parent']['file'])
        archive.write(ROOT/'README.md','C_setpoint/README.md')
        archive.write(SOURCE/'requirements.txt','requirements.txt')
    print(f'Output: {output}',flush=True)
    with generation_progress(output/'training/progress.json',settings['generations'],
                             'C muscle times: generations',enabled=progress):
        winner = train_phase(genome,banks,settings,output/'training',center=genome.center)
    result = finish_run(genome,winner,banks,output)
    result['study'] = spec['study']
    result['muscle_times_ms'] = genome.decode(winner['unit'])[0][TIME_INDICES].tolist()
    result['source_parent_sha256'] = file_hash(parent)
    write_json(output/'result.json',result)
    exp.verify_sources(hashes)
    return result


def sweep(spec, output, parent, jobs=4, workers=4, resume=False, progress=True):
    validate_parent(spec,parent)
    if jobs < 1: raise ValueError('jobs must be positive')
    plan = grid(spec,workers); hashes=source_hashes()
    root=Path(output).resolve()
    expected=dict(runs=plan, sources=hashes, parent_sha256=file_hash(parent), configuration=spec['configuration'],
                  fixed_command_normalized=spec['fixed_command_normalized'])
    if resume and root.exists():
        recorded=exp.read(root/'plan.json');exp.verify_sources(recorded['sources'])
        if recorded != expected: raise ValueError('Resume inputs differ from saved sweep')
    else:
        root.mkdir(parents=True,exist_ok=False);(root/'logs').mkdir()
        write_json(root/'plan.json',expected);write_json(root/'stage.json',spec)
        shutil.copy2(parent,root/'parent_genome.json')
    parent=root/'parent_genome.json';completed={}
    for i,item in enumerate(plan):
        run=root/item['run']
        if (run/'result.json').exists():
            data=exp.read(run/'provenance.json');exp.verify_sources(data['supplemental_code_sha256'])
            if (exp.read(run/'training.json')!=item['settings'] or
                    exp.read(run/'genome_cfg.json')!=spec['configuration'] or
                    file_hash(run/'parent_genome.json')!=file_hash(parent)):
                raise ValueError(f'Completed inputs changed: {run}')
            completed[i]=run_row(root,item)
        elif run.exists():
            backup=root/'interrupted'/f'{i:03d}_{utc().replace(":","-")}'
            backup.parent.mkdir(exist_ok=True);shutil.move(str(run),str(backup))

    def launch(index,item):
        exp.verify_sources(hashes);settings=item['settings']
        command=[sys.executable,str(Path(__file__).resolve()),'train','--config',str(root/'stage.json'),
                 '--parent',str(parent),'--output',str(root/item['run']),
                 '--population',str(settings['population']),'--generations',str(settings['generations']),
                 '--workers',str(settings['workers']),'--no-progress']
        env=os.environ.copy();env.update(NUMBA_NUM_THREADS=str(workers),OMP_NUM_THREADS=str(workers),
                                        OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with (root/'logs'/f'{index:03d}.log').open('w') as stream:
            subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        exp.verify_sources(hashes)
        return run_row(root,item)

    state=dict(status='running',started_utc=utc(),completed=len(completed),total=len(plan))
    write_json(root/'status.json',state)
    try:
        with ProgressBar(len(plan),'C muscle times: sweep runs',initial=len(completed),enabled=progress) as bar, \
                ThreadPoolExecutor(max_workers=jobs) as pool:
            futures={pool.submit(launch,i,item):i for i,item in enumerate(plan) if i not in completed}
            for future in as_completed(futures):
                try: completed[futures[future]]=future.result()
                except BaseException:
                    for pending in futures:pending.cancel()
                    raise
                rows=[completed[i] for i in sorted(completed)]
                write_csv(root/'summary.csv',rows)
                state.update(completed=len(rows),best_so_far=select(rows),updated_utc=utc())
                write_json(root/'status.json',state);bar.update(len(rows))
        rows=[completed[i] for i in sorted(completed)];winner=select(rows)
        shutil.copy2(root/winner['run']/'best_genome.json',root/'best_genome.json')
        state.update(status='completed',selected=winner,finished_utc=utc(),test_used_for_selection=False)
    except BaseException as error:
        state.update(status='failed',error=repr(error));raise
    finally:write_json(root/'status.json',state)
    return state


def plots(run, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from C_setpoint.src.figures import choose_test_cases
    from model import plot_replay
    run,output=Path(run),Path(output);output.mkdir(exist_ok=True)
    genome,unit=exp.load_solution(run/'best_genome.json');physical,command=genome.decode(unit)
    config=genome.controller.data;sim=config['simulation'];cases=exp.make_banks(config)['test']
    fig,axes=plt.subplots(1,3,figsize=(17,5),layout='constrained')
    for filename,y,label in [('history.csv','best_fitness','Train maximum'),
                             ('validation_history.csv','selected_fitness','Validation incumbent')]:
        with (run/'training'/filename).open() as stream:rows=list(csv.DictReader(stream))
        axes[0].plot([int(r['generation']) for r in rows],[float(r[y]) for r in rows],label=label)
    axes[0].set(xlabel='Generation',ylabel='Fitness',title='Muscle-times optimization');axes[0].legend()
    indices=choose_test_cases(cases)
    for i,color in zip(indices,plt.cm.viridis(np.linspace(.05,.95,len(indices)))):
        current=genome.currents(command,cases[i:i+1])[0]
        metrics,trace=simulate(physical,cases[i],genome.controller.mechanics,currents=current,
            duration_s=sim['duration_s'],fitness_window_s=sim['fitness_window_s'],
            settle_angle_deg=sim['settle_angle_deg'],max_firing_rate_hz=sim.get('max_firing_rate_hz'),stride=1)
        t=trace[::10];error=np.degrees(t[:,1]-cases[i,0])
        axes[1].plot(error,t[:,2],color=color,lw=1)
        axes[2].plot(t[:,0],error,color=color,lw=1,label=f'#{i}, target {np.degrees(cases[i,0]):g}°')
    axes[1].set(xlabel='Angle minus target, deg',ylabel='Angular velocity, rad/s',title='Ten test cases')
    axes[2].set(xlabel='Time, s',ylabel='Angle minus target, deg',title='Same test cases');axes[2].legend(fontsize=7)
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(output/'learning_and_dynamics.png',dpi=150);plt.close(fig)
    detailed=plot_replay(dict(trace=trace,case=cases[i]))
    detailed.suptitle(f'C muscle times: test #{i}, target {np.degrees(cases[i,0]):g}°')
    detailed.savefig(output/'subsystems.png',dpi=150);plt.close(detailed)
    write_json(output/'manifest.json',dict(test_indices=indices.tolist(),detailed_index=int(i),
                                          genome_sha256=file_hash(run/'best_genome.json')))


def report(state):
    protocol=state['protocol'];settings=protocol['training'];axes=protocol['sweep']
    lines=[f'Status: **{state["status"]}**.', '',
           'Only four muscle time constants vary within 50–250 ms. Banks and fitness are unchanged.', '',
           f'Grid: M={axes["populations"]}; G={axes["generations"]}; seed={settings["seed"]}; p={settings["mutation_probability"]}.',
           f'The first individual is the original genome. Other individuals use Gaussian sigma_init={settings["initial_sigma"]} in normalized coordinates with reflection; the final quarter is uniform across the full domain.',
           'Selection uses validation only; test is excluded. The selected training is repeated after the sweep.', '']
    if 'selected' in state:
        s=state['selected'];lines += [f'Selected: **{s["population"]} × {s["generations"]}**.', '']
    if 'evaluation' in state:
        lines += ['| Bank | Fitness before → after | Success before → after | Final RMSE, ° | F/E rates, Hz |',
                  '|---|---|---|---|---|']
        for key,b in state['evaluation']['banks'].items():
            a=state['baseline']['banks'][key];rates=b['mean_late_rate_hz']
            lines.append(f'| {key} | {a["fitness"]:.6f} → {b["fitness"]:.6f} | '
                         f'{a["success"]}/{a["cases"]} → {b["success"]}/{b["cases"]} | '
                         f'{b["mean_late_rmse_deg"]:.4f} | {rates[0]:.2f} / {rates[1]:.2f} |')
        lines += ['',f'Times [tau_c F, tau_1 F, tau_c E, tau_1 E], ms: {state["muscle_times_ms"]}.',
                  f'Reproduction: **{state["repeat"]["status"]}**, genomes and numerical arrays matched.']
    return '\n'.join(lines)


def study(spec, output, parent, *, jobs=4, workers=4, resume=False, publish=False, progress=True):
    validate_parent(spec,parent);grid(spec,workers)
    root=Path(output).resolve();hashes=source_hashes()
    if resume and root.exists():
        old=exp.read(root/'plan.json');exp.verify_sources(old['sources'])
        if old['parent_sha256']!=file_hash(parent) or exp.read(root/'input.json')!=spec or old['workers']!=workers:
            raise ValueError('Study resume inputs changed')
    else:
        root.mkdir(parents=True,exist_ok=False)
        write_json(root/'input.json',spec);shutil.copy2(parent,root/'parent_genome.json')
        write_json(root/'plan.json',dict(sources=hashes,parent_sha256=file_hash(parent),workers=workers,jobs=jobs))
    parent=root/'parent_genome.json'
    state=dict(status='running',active_action='baseline',started_utc=utc(),
               protocol=dict(training=spec['training'],sweep=spec['sweep']))
    def save():
        write_json(root/'status.json',state)
        commands=('From `topubsrc`, repeat the full search:\n\n```bash\n'
                  f'python C_setpoint/src/muscle_times.py sweep --config C_setpoint/configs/muscle_times.json '
                  f'--jobs {jobs} --workers {workers} --output results/C_setpoint/muscle_times_new\n```\n\n')
        if 'selected' in state:
            selected=state['selected']
            commands+=('Repeat the selected training from the same original parent:\n\n```bash\n'
                       'python C_setpoint/src/muscle_times.py train --config C_setpoint/configs/muscle_times.json '
                       f'--population {selected["population"]} --generations {selected["generations"]} '
                       f'--workers {workers} --output results/C_setpoint/muscle_times_repeat_new\n```\n\n')
        (root/'README.md').write_text(commands+report(state)+'\n')
        if publish:
            path=ROOT/'README.md';text=path.read_text();start='<!-- MUSCLE_TIMES_START -->';end='<!-- MUSCLE_TIMES_END -->'
            if text.count(start)!=1 or text.count(end)!=1:raise ValueError('Muscle-times README markers missing')
            path.write_text(text.split(start)[0]+start+'\n'+report(state)+'\n'+end+text.split(end)[1])
    save()
    try:
        old,_=exp.load_solution(parent)
        state['baseline']=exp.evaluate(dict(stage=5,configuration=old.controller.data),parent,workers)
        write_json(root/'baseline.json',state['baseline'])
        state['active_action']='sweep';save()
        selected=sweep(spec,root/'sweep',parent,jobs,workers,resume,progress)['selected']
        state.update(selected=selected,active_action='repeat');save()
        chosen=root/'sweep'/selected['run'];repeated=root/'repeat'
        if not (resume and (repeated/'result.json').exists()):
            if repeated.exists():shutil.move(str(repeated),str(root/('interrupted_repeat_'+utc().replace(':','-'))))
            repeat_spec=exp.read(chosen/'stage.json');repeat_spec['training']=exp.read(chosen/'training.json')
            train(repeat_spec,repeated,parent,progress=progress)
        audit=compare(chosen,repeated);write_json(repeated/'reproducibility.json',audit)
        state['repeat']=audit;state['active_action']='evaluation';save()
        evaluation=exp.evaluate(spec,repeated/'best_genome.json',workers)
        write_json(root/'evaluation.json',evaluation)
        state['evaluation']=evaluation
        best,unit=exp.load_solution(repeated/'best_genome.json');physical,command=best.decode(unit)
        original,center=exp.load_solution(parent);old_physical,old_command=original.decode(center)
        if (physical[FROZEN_INDICES].tobytes()!=old_physical[FROZEN_INDICES].tobytes() or
                command.tobytes()!=old_command.tobytes()):raise AssertionError('Frozen genes changed')
        state['muscle_times_ms']=physical[TIME_INDICES].tolist()
        shutil.copy2(repeated/'best_genome.json',root/'best_genome.json')
        state['active_action']='figures';save();plots(repeated,root/'figures')
        exp.verify_sources(hashes)
        if publish:
            if PUBLISHED_GENOME.exists() and file_hash(PUBLISHED_GENOME)!=file_hash(root/'best_genome.json'):
                raise FileExistsError(PUBLISHED_GENOME)
            shutil.copy2(root/'best_genome.json',PUBLISHED_GENOME)
        state.update(status='completed',active_action=None,finished_utc=utc());save()
        write_json(root/'reproducibility.json',dict(**audit,frozen_physical_genes_exact=True,frozen_commands_exact=True))
    except BaseException as error:
        state.update(status='failed',error=repr(error));save();raise
    return state


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('train','sweep','check'))
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--parent',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--population',type=int);parser.add_argument('--generations',type=int)
    parser.add_argument('--jobs',type=int,default=4);parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--resume',action='store_true');parser.add_argument('--publish',action='store_true')
    parser.add_argument('--plan-only',action='store_true');parser.add_argument('--no-progress',action='store_true')
    args=parser.parse_args(argv);spec=exp.read(args.config)
    parent=args.parent or ROOT/'genomes'/spec['source_parent']['file']
    for key in ('population','generations','workers'):
        if getattr(args,key) is not None:spec['training'][key]=getattr(args,key)
    genome=validate_parent(spec,parent);plan=grid(spec,args.workers)
    if args.command=='check' or args.plan_only:
        result=dict(search_coordinates=genome.size,search_names=[genome.names[i] for i in TIME_INDICES],
                    initial_times_ms=genome.decode(genome.center)[0][TIME_INDICES].tolist(),
                    bounds_ms=[50,250],searches=len(plan),training=spec['training'],
                    banks={k:len(v) for k,v in exp.make_banks(spec['configuration']).items()},runs=plan)
        print(json.dumps(result,indent=2));return result
    if args.output is None:parser.error('--output is required')
    if args.command=='train':
        if args.resume or args.publish:parser.error('--resume/--publish require sweep')
        return train(spec,args.output,parent,progress=not args.no_progress)
    return study(spec,args.output,parent,jobs=args.jobs,workers=args.workers,resume=args.resume,
                 publish=args.publish,progress=not args.no_progress)


if __name__=='__main__':main()

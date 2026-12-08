"""D CLI: replay, bank evaluation, training and genome verification."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
import json
import multiprocessing as mp
from pathlib import Path
import platform
import shutil
import sys
import zipfile
from importlib.metadata import version

import numpy as np
from .evolution import Schedule, optimize, reflect, fitness
from .genome import TrajectoryGenome, load_solution, file_hash, write_json
from .trajectory import METRIC_COLUMNS, ACTIVITY_METRIC_COLUMNS, replay, sine_case, sine_reference, trajectory_banks
from .fitness import fitness_parameters,fitness_metadata,FITNESS_VERSION
from .dynamics import MODEL, TRACE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
_WORKER = {}

def read(path):
    return json.loads(Path(path).read_text())

def write_csv(path, rows):
    if not rows: return
    with Path(path).open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)

def source_hashes():
    return {str(p.relative_to(ROOT)):file_hash(p) for p in sorted((ROOT/'src').glob('*.py'))}

def resolve(path):
    path=Path(path).expanduser()
    return (path if path.is_absolute() else ROOT/path).resolve()

def initialize_worker(mechanics, banks, activity=False):
    """Cache immutable reference arrays once per worker, avoiding repeated IPC."""
    _WORKER.clear()
    _WORKER.update(mechanics=np.asarray(mechanics), banks=banks, references={},activity=activity)


def evaluate_task(task):
    """Evaluate one physical solution on a named bank, preserving episode order."""
    physical, coefficients, bank, tau = task
    if bank not in _WORKER['references']:
        _WORKER['references'][bank] = [sine_reference(spec) for spec in _WORKER['banks'][bank]]
    return np.array([replay(physical, coefficients, _WORKER['mechanics'], spec,
                            reference=reference, tau_s=tau, stride=0,activity=_WORKER['activity'])['metrics']
                     for spec, reference in zip(_WORKER['banks'][bank], _WORKER['references'][bank])])


class Evaluator:
    """Evaluate complete candidate banks with a persistent deterministic pool."""

    def __init__(self, genome, banks, workers=1, fitness_config=None):
        """Store a genome codec and banks; defer process creation until entry."""
        if not isinstance(workers, int) or workers < 1:
            raise ValueError('workers must be a positive integer')
        self.genome, self.banks, self.workers, self.pool = genome, banks, workers, None
        self.fitness_config=fitness_config

    def __enter__(self):
        """Start spawn workers, or initialize the same serial evaluation path."""
        args = (self.genome.controller.mechanics, self.banks, self.fitness_config is not None)
        if self.workers > 1:
            self.pool = ProcessPoolExecutor(self.workers, mp_context=mp.get_context('spawn'),
                                           initializer=initialize_worker, initargs=args)
        else:
            initialize_worker(*args)
        return self

    def __exit__(self, *args):
        """Release all workers after outstanding evaluations have completed."""
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def evaluate(self, population, bank, tau):
        """Return robust fitness and all per-trajectory metrics for every genome."""
        tasks = [(*self.genome.decode(unit), bank, float(tau)) for unit in population]
        metrics = np.array(list(self.pool.map(evaluate_task, tasks) if self.pool else map(evaluate_task, tasks)))
        return np.array([fitness(row,self.fitness_config) for row in metrics]), metrics


def summarize(name, metrics, specs, fitness_config=None):
    """Report aggregate tracking errors and failures without dropping hard cases."""
    full = np.isclose(metrics[:, 1], [spec['duration_s'] for spec in specs], rtol=0, atol=1e-8)
    final_target = np.array([sine_reference(spec)[-1, 0] for spec in specs])
    full &= (metrics[:, 0] >= 0) & (abs(metrics[:, 8]+final_target) <= np.pi/2)
    result=dict(method=name, fitness=float(fitness(metrics,fitness_config)), count=len(metrics),
                survived=int(full.sum()), successes=int(metrics[:, 5].sum()),
                mean_rmse_deg=float(np.rad2deg(metrics[:, 2]).mean()),
                worst_rmse_deg=float(np.rad2deg(metrics[:, 2]).max()),
                mean_in_band_fraction=float(metrics[:, 6].mean()),
                mean_velocity_rmse_rad_s=float(metrics[:, 7].mean()))
    if fitness_config is not None:
        result.update(mean_rate_hz=metrics[:,11:13].mean(axis=0).tolist(),
            max_rate_hz=metrics[:,11:13].max(axis=0).tolist(),
            both_active=int(np.all(metrics[:,9:11]>0,axis=1).sum()),per_frequency=[])
        freq=np.array([1/s['period_s'] for s in specs])
        for f in np.unique(freq):
            mask=freq==f;m=metrics[mask]
            result['per_frequency'].append(dict(frequency_hz=float(f),cases=len(m),
                fitness=fitness(m,fitness_config),successes=int(m[:,5].sum()),survived=int(full[mask].sum()),
                mean_rmse_deg=float(np.rad2deg(m[:,2]).mean()),
                mean_in_band_fraction=float(m[:,6].mean()),
                mean_rate_hz=m[:,11:13].mean(axis=0).tolist(),max_rate_hz=m[:,11:13].max(axis=0).tolist()))
    return result


def train_mode(output, evaluator, center, tau, mode, settings, initialization=None):
    """Fine-tune one search subspace while retaining generation zero for validation."""
    output.mkdir(parents=True, exist_ok=False)
    genome = evaluator.genome
    indices = np.arange(genome.controller.size, genome.size) if mode == 'command_only' else np.arange(genome.size)
    checkpoints = {1, settings['generations'], *range(settings['validation_every'], settings['generations']+1,
                                                      settings['validation_every'])}
    initial_score, initial_metrics = evaluator.evaluate([center], 'validation', tau)
    winner = dict(score=float(initial_score[0]), unit=center.copy(), generation=0, individual=0)
    (output/'best_genomes').mkdir()
    genome.save(output/'best_genomes/g0000_i000.json',center,current_tau_s=tau,mode=mode,
                selected_generation=0,validation_fitness=winner['score'],
                **(dict(fitness_version=FITNESS_VERSION,fitness_protocol=fitness_metadata({'fitness':evaluator.fitness_config}))
                   if evaluator.fitness_config is not None else {}))
    validation_rows = [dict(generation=0, best_validation_fitness=winner['score'], selected_generation=0)]
    np.savez_compressed(output/'validation_000.npz', population=center[None], scores=initial_score,
                        metrics=initial_metrics)

    def expand(population):
        """Insert optimized coordinates into a copied full chromosome."""
        full = np.tile(center, (len(population), 1))
        full[:, indices] = population
        return full

    def evaluate(population):
        """Evaluate the current search subspace on training trajectories only."""
        return evaluator.evaluate(expand(population), 'training', tau)

    def checkpoint(generation, population, scores, metrics, history, rng_state):
        """Persist every population; validate prescribed checkpoints independently."""
        full = expand(population)
        decoded = [genome.decode(row) for row in full]
        np.savez_compressed(output/f'generation_{generation:03d}.npz', population=full,
                            search_population=population, scores=scores, metrics=metrics,
                            physical=np.array([np.r_[p, c.ravel()] for p, c in decoded]))
        if generation==1:
            np.savez_compressed(output/'initial_population.npz',population=full,search_population=population,
                                physical=np.array([np.r_[p,c.ravel()] for p,c in decoded]))
        write_csv(output/'history.csv', history)
        write_json(output/'progress.json',dict(generation=generation,generations=settings['generations']))
        write_json(output/'resume.json', dict(generation=generation, rng_state=rng_state, history=history,
                                             search_indices=indices.tolist()))
        if generation in checkpoints:
            val_scores, val_metrics = evaluator.evaluate(full, 'validation', tau)
            np.savez_compressed(output/f'validation_{generation:03d}.npz', population=full,
                                scores=val_scores, metrics=val_metrics)
            best = int(np.argmax(val_scores))
            if val_scores[best] > winner['score']:
                winner.update(score=float(val_scores[best]), unit=full[best].copy(), generation=generation,
                              individual=best)
                genome.save(output/'best_genomes'/f'g{generation:04d}_i{best:03d}.json',winner['unit'],
                            current_tau_s=tau,mode=mode,selected_generation=generation,
                            validation_fitness=winner['score'],
                            **(dict(fitness_version=FITNESS_VERSION,fitness_protocol=fitness_metadata({'fitness':evaluator.fitness_config}))
                            if evaluator.fitness_config is not None else {}))
            validation_rows.append(dict(generation=generation, best_validation_fitness=float(val_scores[best]),
                                        selected_generation=winner['generation']))
            write_csv(output/'validation_history.csv', validation_rows)
            genome.save(output/'best_genome.json', winner['unit'], current_tau_s=tau, mode=mode,
                         selected_generation=winner['generation'], individual=winner['individual'],
                         validation_fitness=winner['score'],
                         **(dict(fitness_version=FITNESS_VERSION,fitness_protocol=fitness_metadata({'fitness':evaluator.fitness_config}))
                            if evaluator.fitness_config is not None else {}))

    center_search = center[indices]
    candidates=None
    if initialization is None:
        rng = np.random.default_rng(settings['seed']+1000)
        candidates = reflect(center_search+rng.normal(0, .012, (settings['population']-1, len(indices))))
    schedule = Schedule(settings['sigma_start'], settings['sigma_end'],
                        settings['mutation_probability'], settings['mutation_probability'])
    optimize(center_search, evaluate, size=settings['population'], generations=settings['generations'],
             seed=settings['seed'], schedule=schedule, on_state=checkpoint, initial_candidates=candidates)
    write_json(output/'selection.json', {k:v for k, v in winner.items() if k != 'unit'})
    return winner['unit']


def load_inputs(config, genome_path=None):
    """Resolve all inputs locally; retain the saved normalized chromosome exactly."""
    spec=read(config)
    if spec.get('schema')!='setangle_experiment_v1':raise ValueError('Unknown experiment schema')
    if spec['mode'] not in ('command_only','joint'):raise ValueError('mode must be command_only or joint')
    path=resolve(genome_path or spec['source_genome'])
    cfg,physical,coefficients,saved_tau,payload=load_solution(path)
    genome=TrajectoryGenome(cfg);unit=np.asarray(payload['normalized'],dtype=float)
    tau=saved_tau if spec['current_tau_s'] is None else float(spec['current_tau_s'])
    if not np.isfinite(tau) or tau<0:raise ValueError('current_tau_s must be nonnegative')
    settings=spec['training']
    expected={'population','generations','seed','mutation_probability','sigma_start','sigma_end','validation_every'}
    if set(settings)!=expected:raise ValueError('Unknown/missing training keys')
    for key,minimum in [('population',3),('generations',1),('seed',0),('validation_every',1)]:
        if type(settings[key]) is not int or settings[key]<minimum:raise ValueError(f'Invalid {key}')
    Schedule(settings['sigma_start'],settings['sigma_end'],settings['mutation_probability'],settings['mutation_probability'])
    if 'fitness' in spec:fitness_parameters(spec)
    if spec.get('initial_population') not in (None,{'method':'abc_mixture_v1','sigma':.1}):
        raise ValueError('Unknown initial_population; supported: abc_mixture_v1, sigma=0.1')
    trajectory_banks(spec['banks'])
    return spec,path,genome,unit,tau


def evaluate(genome, unit, banks, tau, workers=1, fitness_config=None):
    reports={};arrays={}
    with Evaluator(genome,banks,workers,fitness_config) as evaluator:
        for name in ('training','validation','test'):
            _,metrics=evaluator.evaluate([unit],name,tau)
            arrays[name]=metrics[0];reports[name]=summarize(name,metrics[0],banks[name],fitness_config)
    return reports,arrays


def train(config, output, genome_path=None, *, workers=1, overrides=None, mode=None):
    spec,path,genome,unit,tau=load_inputs(config,genome_path)
    if overrides:spec['training'].update(overrides)
    if mode is not None:spec['mode']=mode
    # Reuse the same complete validation for effective CLI overrides.
    if spec['mode'] not in ('command_only','joint'):raise ValueError('Invalid mode')
    settings=spec['training']
    for key,minimum in [('population',3),('generations',1),('seed',0),('validation_every',1)]:
        if type(settings[key]) is not int or settings[key]<minimum:raise ValueError(f'Invalid {key}')
    Schedule(settings['sigma_start'],settings['sigma_end'],settings['mutation_probability'],settings['mutation_probability'])
    if type(workers) is not int or workers<1:raise ValueError('workers must be positive')
    banks=trajectory_banks(spec['banks']);hashes=source_hashes()
    fit=fitness_parameters(spec) if 'fitness' in spec else None
    fitness_version=FITNESS_VERSION if fit is not None else 'D_tracking_v1'
    columns=ACTIVITY_METRIC_COLUMNS if fit is not None else METRIC_COLUMNS
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    shutil.copy2(path,output/'parent_genome.json')
    write_json(output/'config.json',spec);write_json(output/'banks.json',banks)
    provenance=dict(model=MODEL,fitness_version=fitness_version,dt_ms=.1,sources=hashes,
        parent_sha256=file_hash(path),configuration_sha256=file_hash(output/'config.json'),
        workers=workers,python=platform.python_version(),libraries={k:version(k) for k in ('numpy','numba')},
        selection='validation only, including generation zero; tests never select',
        initial_population='center + reflected Gaussian sigma=0.012, PCG64(seed+1000); all M-1 candidates supplied to legacy GA')
    if fit is not None:provenance['fitness_protocol']=fitness_metadata(spec)
    if spec.get('initial_population'):
        provenance['initial_population']='PCG64(seed); reflected Gaussian sigma=0.1; row 0 exact parent; last max(1,M//4) rows uniform [0,1]'
    write_json(output/'provenance.json',provenance)
    with zipfile.ZipFile(output/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in hashes:z.write(ROOT/name,name)
        z.write(ROOT/'requirements.txt','requirements.txt');z.write(ROOT/'README.md','README.md')
        replay_spec=deepcopy(spec);replay_spec['source_genome']='genomes/source.json'
        z.writestr('configs/replay.json',json.dumps(replay_spec,indent=2)+'\n')
        z.write(path,'genomes/source.json')
    state=dict(status='running',mode=spec['mode'],training=settings)
    write_json(output/'status.json',state)
    try:
        with Evaluator(genome,banks,workers,fit) as evaluator:
            winner=train_mode(output/'training',evaluator,unit,tau,spec['mode'],settings,spec.get('initial_population'))
            reports={}
            for name in ('training','validation','test'):
                scores,metrics=evaluator.evaluate([winner],name,tau)
                reports[name]=summarize(name,metrics[0],banks[name],fit)
                np.savez_compressed(output/f'{name}_metrics.npz',scores=scores,metrics=metrics[0],columns=columns)
        selection=read(output/'training/selection.json')
        genome.save(output/'best_genome.json',winner,current_tau_s=tau,mode=spec['mode'],
                    training=settings,source_parent_sha256=file_hash(path),selection=selection,fitness_version=fitness_version,
                    **(dict(fitness_protocol=fitness_metadata(spec)) if fit is not None else {}))
        if source_hashes()!=hashes:raise ValueError('Sources changed during training')
        result=dict(status='completed',mode=spec['mode'],training=settings,selected_generation=selection['generation'],
                    validation_fitness=selection['score'],banks=reports,test_used_for_selection=False)
        if fit is not None:result.update(fitness_version=fitness_version,fitness_protocol=fitness_metadata(spec))
        write_json(output/'result.json',result);state.update(status='completed')
    except BaseException as error:
        state.update(status='failed',error=repr(error));raise
    finally:write_json(output/'status.json',state)
    return result


def repeat(run, output, workers=1):
    """Repeat a training from its copied initial genome and compare every saved array."""
    run,output=Path(run).resolve(),Path(output).resolve();p=read(run/'provenance.json')
    if p['sources']!=source_hashes():raise ValueError('Sources differ from original training')
    if file_hash(run/'parent_genome.json')!=p['parent_sha256']:raise ValueError('Parent changed')
    if file_hash(run/'config.json')!=p['configuration_sha256']:raise ValueError('Configuration changed')
    train(run/'config.json',output,run/'parent_genome.json',workers=workers)
    if read(run/'result.json')!=read(output/'result.json'):
        raise ValueError('Repeated training produced different result metrics')
    if (run/'best_genome.json').read_bytes()!=(output/'best_genome.json').read_bytes():
        raise ValueError('Repeated training produced a different genome')
    count=0
    for path in run.rglob('*.npz'):
        relative=path.relative_to(run)
        with np.load(path) as a,np.load(output/relative) as b:
            if a.files!=b.files:
                raise ValueError(f'Archive fields differ: {relative}')
            for key in a.files:
                if (a[key].shape!=b[key].shape or a[key].dtype!=b[key].dtype
                        or a[key].tobytes()!=b[key].tobytes()):
                    raise ValueError(f'Archive array differs: {relative}, {key}')
                count+=1
    for name in ('history.csv','validation_history.csv'):
        histories=[]
        for folder in (run,output):
            with (folder/'training'/name).open() as stream:
                histories.append([{k:v for k,v in row.items() if k!='elapsed_s'} for row in csv.DictReader(stream)])
        if histories[0]!=histories[1]:
            raise ValueError(f'Repeated history differs: {name}')
    audit=dict(status='passed',genome_sha256=file_hash(output/'best_genome.json'),exact_arrays=count,
               history_equal_except_elapsed=True)
    write_json(output/'reproducibility.json',audit);return audit


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('check','simulate','evaluate','train','repeat'))
    parser.add_argument('--config',type=Path,default=ROOT/'configs/experiment.json')
    parser.add_argument('--genome',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--run',type=Path);parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--mode',choices=('command_only','joint'))
    parser.add_argument('--population',type=int);parser.add_argument('--generations',type=int)
    args=parser.parse_args(argv)
    if args.command=='repeat':
        if args.run is None or args.output is None:parser.error('repeat requires --run and --output')
        result=repeat(args.run,args.output,args.workers)
    elif args.command=='train':
        if args.output is None:parser.error('train requires --output')
        overrides={k:getattr(args,k) for k in ('population','generations') if getattr(args,k) is not None}
        result=train(args.config,args.output,args.genome,workers=args.workers,overrides=overrides,mode=args.mode)
    else:
        spec,path,genome,unit,tau=load_inputs(args.config,args.genome);banks=trajectory_banks(spec['banks'])
        if args.command=='check':
            result=dict(genome=str(path),sha256=file_hash(path),free_coordinates=genome.size,
                        current_tau_s=tau,banks={k:len(v) for k,v in banks.items()},training=spec['training'])
        elif args.command=='simulate':
            if args.output is None:parser.error('simulate requires --output')
            from .figures import simulate_figure
            result=simulate_figure(path,sine_case(**spec['example']),args.output,tau_s=tau)
        else:
            fit=fitness_parameters(spec) if 'fitness' in spec else None
            reports,arrays=evaluate(genome,unit,banks,tau,args.workers,fit)
            result=dict(genome_sha256=file_hash(path),banks=reports,model=MODEL,
                        fitness_version=FITNESS_VERSION if fit is not None else 'D_tracking_v1')
            if args.output is not None:
                args.output.mkdir(parents=True,exist_ok=False)
                write_json(args.output/'evaluation.json',result)
                np.savez_compressed(args.output/'metrics.npz',**arrays)
    print(json.dumps(result,indent=2));return result


if __name__=='__main__':main()

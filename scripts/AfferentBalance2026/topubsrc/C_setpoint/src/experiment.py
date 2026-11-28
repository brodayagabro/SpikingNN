"""C: five stages of joint control/current learning for fixed target angles.

Each episode receives two constant currents, cubic functions of its TARGET.
The stage changes the banks, never the polynomial coordinate scale. Numerical
dynamics and genetic operators come from the unchanged shared topubsrc core.
"""
import argparse
from copy import deepcopy
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import sys
import zipfile

import numba
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent
sys.path.insert(0, str(SOURCE))
from genome import (GenomeConfig, NAMES, file_hash, write_json,
                    load_solution as load_balance_solution)
from evolution import train_phase, finish_run, validate_search, write_csv
from model import (balance_banks, evaluate_population, fitness, fitness_parameters,
    fitness_metadata, FITNESS_VERSION, MODEL, METRIC_COLUMNS, PARAMETERS,
    PARAMETER_NAMES, validate_duration, validate_fitness_window,
    validate_settle_angle, firing_interval_steps)

STAGES = (1, 2, 3, 4, 5)
GENOMES = ('01_initial_C.json', '02_angles10.json', '03_angles20.json',
           '04_angles30.json', '05_angles40.json', '06_angles50.json')
SOURCE_PARENT = '00_B_parent.json'
SCHEMA = 'afferent_cubic_setpoint_v1'


def read(path):
    return json.loads(Path(path).read_text())


def array_hash(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def history_hash(path):
    """Hash all history values except elapsed wall time."""
    with Path(path).open() as stream:
        rows=[{k:v for k,v in row.items() if k!='elapsed_s'} for row in csv.DictReader(stream)]
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()


class CubicGenome:
    """52 physical controller genes plus eight independent cubic coefficients.

    I_i(target) = c_i0 + c_i1*x + c_i2*x**2 + c_i3*x**3;
    x = target_rad / radians(angle_scale_deg). The scale is fixed between stages.
    Coefficients use a linear [-bound,+bound] domain. The controller uses its
    existing mixed linear/log domains. No feedback from measured angle is added.
    """
    kind = 'polynomial'
    degree = 3
    width = 4

    def __init__(self, config):
        self.controller=GenomeConfig(config)
        if config['experiment']!='C_setpoint' or self.controller.mirror_symmetry:
            raise ValueError('C_setpoint requires independent flexor/extensor coordinates')
        settings=config['setpoint']
        expected={'degree','angle_scale_deg','coefficient_bound','targets_deg',
                  'validation_targets_deg','test_targets_deg'}
        if set(settings)!=expected or type(settings['degree']) is not int or settings['degree']!=3:
            raise ValueError('setpoint must define cubic degree=3 and its scale, bound and three target banks')
        for key in ('angle_scale_deg','coefficient_bound'):
            if (isinstance(settings[key],bool) or not isinstance(settings[key],(int,float)) or
                    not np.isfinite(settings[key]) or settings[key]<=0):
                raise ValueError(f'setpoint.{key} must be finite and positive')
        self.scale=float(settings['angle_scale_deg']);self.bound=float(settings['coefficient_bound'])
        self.targets=np.asarray(settings['targets_deg'],dtype=float)
        for key in ('targets_deg','validation_targets_deg','test_targets_deg'):
            targets=np.asarray(settings[key],dtype=float)
            if (targets.ndim!=1 or len(targets)<5 or not np.isfinite(targets).all()
                    or np.any(np.diff(targets)<=0) or np.any(abs(targets)>=90)
                    or 0. not in targets):
                raise ValueError(f'setpoint.{key}: at least five increasing finite targets inside +/-90, including zero')
            if not set(self.targets).issubset(set(targets)):
                raise ValueError(f'setpoint.{key} must include all training targets')
        self.names=(*NAMES,*(f'command.cubic.neuron_{i}.c{k}' for i in range(2) for k in range(4)))

    @property
    def size(self):
        return self.controller.size+8

    @property
    def specification(self):
        return dict(kind='polynomial',degree=3,angle_scale_deg=self.scale,
                    coefficient_bound=self.bound,order='neuron-major, ascending powers',
                    variable='target_rad / radians(angle_scale_deg)',current_units='model units')

    def decode(self, unit):
        unit=np.asarray(unit,dtype=float)
        if unit.shape!=(self.size,) or not np.isfinite(unit).all() or np.any((unit<0)|(unit>1)):
            raise ValueError(f'Expected {self.size} finite normalized coordinates in [0,1]')
        n=self.controller.size
        return self.controller.decode(unit[:n]),((2*unit[n:]-1)*self.bound).reshape(2,4)

    def encode(self, physical, command):
        command=np.asarray(command,dtype=float)
        if command.shape!=(2,4) or not np.isfinite(command).all() or np.any(abs(command)>self.bound):
            raise ValueError('Expected two finite bounded cubic coefficient rows')
        return np.r_[self.controller.encode(physical),.5+.5*command.ravel()/self.bound]

    def currents(self, command, cases):
        """K by 2 constant episode currents; only case column 0 (target) is read."""
        command=np.asarray(command,dtype=float)
        x=np.asarray(cases)[:,0]/np.deg2rad(self.scale)
        return np.column_stack([((c[3]*x+c[2])*x+c[1])*x+c[0] for c in command])

    def payload(self, unit, **metadata):
        physical,command=self.decode(unit)
        fields=deepcopy(self.controller.data['parameters'])
        for field,value in zip(fields,physical):field['value']=float(value)
        for i,name in enumerate(self.names[52:]):
            neuron,power=divmod(i,4)
            fields.append(dict(index=52+i,name=name,value=float(command.ravel()[i]),mutable=True,
                minimum=-self.bound,maximum=self.bound,scale='linear',unit='model units',
                description=f'Coefficient c{power} for neuron {neuron}; independent of measured state.'))
        return dict(schema=SCHEMA,configuration=self.controller.data,
            configuration_sha256=self.controller.signature,command=self.specification,
            names=list(self.names),parameters=fields,physical=np.r_[physical,command.ravel()].tolist(),
            normalized=np.asarray(unit).tolist(),metadata=metadata)

    def save(self, path, unit, **metadata):
        write_json(path,self.payload(unit,**metadata))


def make_genome(config):
    return CubicGenome(config)


def load_solution(path):
    """Load the self-contained C format without consulting live stage configs."""
    data=deepcopy(path) if isinstance(path,dict) else read(path)
    if data.get('schema')!=SCHEMA:raise ValueError('Expected a portable cubic C genome')
    genome=make_genome(data['configuration'])
    if (data['configuration_sha256']!=genome.controller.signature or
            data['command']!=genome.specification or data['names']!=list(genome.names)):
        raise ValueError('Genome configuration, command scale or names changed')
    unit=np.asarray(data['normalized'],dtype=float);physical,command=genome.decode(unit)
    if not np.array_equal(np.r_[physical,command.ravel()],data['physical']):
        raise ValueError('Saved physical genes differ from normalized coordinates')
    return genome,unit


def make_banks(config, kind='polynomial'):
    """Cross independent absolute initial states with all target anchors.

    5 targets x 8 train states, 9 x 12 validation states, 17 x 24 test states.
    Validation/test include unseen intermediate targets. Counts and seeds are
    configuration data; no epoch redraw or target-relative initial shift occurs.
    """
    if kind!='polynomial':raise ValueError('C uses cubic commands directly, without a table stage')
    genome=make_genome(config)
    sim=config['simulation']
    if sim.get('bank_protocol')!='cubic_setpoint_lhs_v1':raise ValueError('Unknown C bank protocol')
    initial=balance_banks(sim);banks={}
    for name,key in [('training','targets_deg'),('validation','validation_targets_deg'),('test','test_targets_deg')]:
        blocks=[]
        for target in config['setpoint'][key]:
            block=initial[name].copy();block[:,0]=np.deg2rad(target);blocks.append(block)
        banks[name]=np.concatenate(blocks)
    sets=[set(map(tuple,cases)) for cases in banks.values()]
    if any(sets[i]&sets[j] for i in range(3) for j in range(i+1,3)):
        raise ValueError('Train, validation and test must be disjoint')
    return banks


def load_stage(stage, path=None):
    if stage not in STAGES:raise ValueError('stage must be 1..5')
    spec=read(path or ROOT/'configs'/f'stage{stage}.json')
    if spec['stage']!=stage:raise ValueError('Configuration stage differs from --stage')
    config=spec['configuration'];make_genome(config);make_banks(config)
    sim=config['simulation']
    validate_duration(sim['duration_s']);validate_fitness_window(sim['fitness_window_s'])
    validate_settle_angle(sim['settle_angle_deg']);firing_interval_steps(sim.get('max_firing_rate_hz'))
    fitness_parameters(config)
    settings=spec['training']
    if type(settings['workers']) is not int or settings['workers']<1:raise ValueError('workers must be positive integer')
    validate_search({**settings,'workers':min(settings['workers'],numba.config.NUMBA_NUM_THREADS)})
    return spec


def import_parent(source, output, spec=None):
    """Preserve all B controller coordinates exactly and append eight zero coefficients."""
    spec=load_stage(1) if spec is None else spec
    old,unit=load_balance_solution(source);genome=make_genome(spec['configuration'])
    if old.kind!='none' or old.controller.data['experiment']!='B_balance':
        raise ValueError('Import requires the portable B balance parent')
    if old.controller.data['mechanics']!=genome.controller.data['mechanics']:
        raise ValueError('B/C mechanics differ')
    if not np.array_equal(old.controller.free,genome.controller.free):raise ValueError('B/C free coordinates differ')
    for a,b in zip(old.controller.data['parameters'],genome.controller.data['parameters']):
        if any(a.get(k)!=b.get(k) for k in ('name','minimum','maximum','scale','mutable')):
            raise ValueError(f'B/C domain differs: {a["name"]}')
    converted=np.r_[unit,np.full(8,.5)]
    physical,command=genome.decode(converted)
    if physical.tobytes()!=old.decode(unit)[0].tobytes() or np.any(command):
        raise AssertionError('B physical genes changed or commands are not zero')
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    genome.save(output,converted,stage=0,origin='B final controller; eight zero cubic coefficients',
        source_sha256=file_hash(source),physical_genes_byte_identical=True,physical_sha256=array_hash(physical))
    return dict(status='imported',source_sha256=file_hash(source),imported_sha256=file_hash(output),
                physical_genes_byte_identical=True,initial_coefficients=command.tolist())


def exact_center(genome, saved):
    """Pass normalized genes between stages; never refit or rescale the cubic law."""
    source,unit=saved
    for key in ('experiment','dt_ms','parameters','mechanics'):
        if source.controller.data[key]!=genome.controller.data[key]:
            raise ValueError(f'Parent differs in {key}; implicit clipping/reset is forbidden')
    if source.specification!=genome.specification:raise ValueError('Parent command scale/domain differs')
    for a,b in zip(source.decode(unit),genome.decode(unit)):
        if a.tobytes()!=b.tobytes():raise AssertionError('Parent genes changed')
    return unit.copy()


def source_hashes():
    paths=[SOURCE/name for name in ('model.py','genome.py','evolution.py')]
    paths+=sorted((ROOT/'src').glob('*.py'))
    return {str(p.relative_to(SOURCE)):file_hash(p) for p in paths}


def verify_sources(expected):
    for name,digest in expected.items():
        if file_hash(SOURCE/name)!=digest:raise ValueError(f'Source changed: {name}')


def train(spec, output, parent=None):
    """Run the shared GA from an explicit C parent, recording complete provenance."""
    if parent is None:raise ValueError('Every C stage requires an explicit --parent')
    config,settings=deepcopy(spec['configuration']),deepcopy(spec['training'])
    genome=make_genome(config);banks=make_banks(config)
    validate_search(settings)
    saved=load_solution(parent);center=exact_center(genome,saved)
    hashes=source_hashes();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    write_json(output/'stage.json',spec);write_json(output/'genome_cfg.json',config)
    write_json(output/'training.json',settings);shutil.copy2(parent,output/'parent_genome.json')
    lineage=dict(stage=spec['stage'],method='joint_cubic_fine_tuning',
        parent_coordinate_sha256=array_hash(center),exact_normalized_parent=True,rng_reset=True,
        schedule_reset=True,training={k:v for k,v in settings.items() if k!='workers'},
        initial_conditions=config['simulation']['initial_conditions'],command=genome.specification,
        training_targets_deg=config['setpoint']['targets_deg'])
    provenance=dict(model=MODEL,stage=spec['stage'],smoke_test=False,python=platform.python_version(),
        numpy=np.__version__,numba=numba.__version__,scipy=version('scipy'),llvmlite=version('llvmlite'),
        platform=platform.platform(),machine=platform.machine(),argv=sys.argv,
        initialization='explicit_warm_start',archive_genomes_used=True,rng='numpy.random.PCG64',
        fitness_version=FITNESS_VERSION,fitness_protocol=fitness_metadata(config),metric_columns=list(METRIC_COLUMNS),
        fitness_window_s=config['simulation']['fitness_window_s'],settle_angle_deg=config['simulation']['settle_angle_deg'],
        receptor_constants=dict(zip(PARAMETER_NAMES,PARAMETERS)),finetuning=lineage,
        configuration_sha256=file_hash(output/'genome_cfg.json'),training_sha256=file_hash(output/'training.json'),
        stage_sha256=file_hash(output/'stage.json'),parent_sha256=file_hash(output/'parent_genome.json'),
        code_sha256=hashes,supplemental_code_sha256=hashes)
    write_json(output/'provenance.json',provenance)
    with zipfile.ZipFile(output/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for name in hashes:archive.write(SOURCE/name,name)
        archive.write(output/'stage.json',f'C_setpoint/configs/stage{spec["stage"]}.json')
        archive.write(ROOT/'README.md','C_setpoint/README.md')
        archive.write(SOURCE/'requirements.txt','requirements.txt')
    print(f'Output: {output}',flush=True)
    winner=train_phase(genome,banks,settings,output/'training',center=center)
    result=finish_run(genome,winner,banks,output)
    result['finetuning']=lineage;write_json(output/'result.json',result)
    write_json(output/'finetuning.json',lineage)
    for path in [output/'best_genome.json',output/'training/best_genome.json',
                 *sorted((output/'training/best_genomes').glob('*genome.json'))]:
        payload=read(path);payload['metadata']['finetuning']=lineage;write_json(path,payload)
    selection=read(output/'training/selection.json')
    selection['genome_sha256']=file_hash(output/'training'/selection['genome'])
    write_json(output/'training/selection.json',selection)
    with (output/'training/best_history.csv').open() as stream:rows=list(csv.DictReader(stream))
    for row in rows:row['genome_sha256']=file_hash(output/'training'/row['genome'])
    write_csv(output/'training/best_history.csv',rows)
    verify_sources(hashes)
    print(json.dumps({k:result[k] for k in ('training','validation','test')},indent=2),flush=True)
    return result


def evaluate(spec, path, workers=1):
    """Evaluate every fixed bank and target; report activity without selection."""
    genome=make_genome(spec['configuration']);unit=exact_center(genome,load_solution(path))
    numba.set_num_threads(workers);reports={};sim=spec['configuration']['simulation']
    def summarize(score,m):
        return dict(fitness=float(score),success=int(m[:,5].sum()),cases=len(m),
            mean_late_rmse_deg=float(np.degrees(m[:,7]).mean()),
            mean_late_rate_hz=m[:,11:13].mean(axis=0).tolist(),
            max_late_rate_hz=m[:,11:13].max(axis=0).tolist(),
            both_active_late_cases=int(((m[:,9]>0)&(m[:,10]>0)).sum()))
    for name,cases in make_banks(spec['configuration']).items():
        scores,metrics=evaluate_population(genome,unit[None],cases,sim['duration_s']);m=metrics[0]
        report=summarize(scores[0],m);report['targets']=[]
        for target in np.unique(cases[:,0]):
            subset=m[cases[:,0]==target]
            report['targets'].append(dict(target_deg=float(np.degrees(target)),
                **summarize(fitness(subset,**fitness_parameters(spec['configuration'])),subset)))
        reports[name]=report
    return dict(stage=spec['stage'],genome_sha256=file_hash(path),used_for_selection=False,banks=reports)


def chain(output, workers=None, parent=None):
    """Train all five selected budgets, each from the fresh preceding result."""
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    parent=Path(parent or ROOT/'genomes'/GENOMES[0]);state=dict(status='running',stages=[])
    try:
        for stage in STAGES:
            spec=load_stage(stage)
            if workers is not None:spec['training']['workers']=workers
            state['active_stage']=stage;write_json(output/'status.json',state)
            result=train(spec,output/f'stage{stage}',parent)
            parent=output/f'stage{stage}/best_genome.json';state['stages'].append(dict(stage=stage,result=result))
        state.update(status='completed',active_stage=None)
    except BaseException as error:
        state.update(status='failed',error=repr(error));raise
    finally:write_json(output/'status.json',state)
    return state


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    train_parser=sub.add_parser('train',help='Joint fine-tuning from an explicit parent')
    test=sub.add_parser('evaluate',help='Evaluate a genome on every bank and target')
    check=sub.add_parser('check',help='Validate a stage without training')
    for p in (train_parser,test,check):
        p.add_argument('--stage',type=int,choices=STAGES,required=True);p.add_argument('--config',type=Path)
    train_parser.add_argument('--parent',type=Path,required=True);train_parser.add_argument('--output',type=Path,required=True)
    for name in ('population','generations','workers'):train_parser.add_argument('--'+name,type=int)
    test.add_argument('--genome',type=Path,required=True);test.add_argument('--workers',type=int,default=4)
    test.add_argument('--output',type=Path)
    full=sub.add_parser('chain',help='Train five selected budgets from fresh predecessors')
    full.add_argument('--output',type=Path,required=True);full.add_argument('--workers',type=int);full.add_argument('--parent',type=Path)
    imported=sub.add_parser('import-parent',help='Preserve B genes and append zero cubic coefficients')
    imported.add_argument('--source',type=Path,default=ROOT/'genomes'/SOURCE_PARENT);imported.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.command=='import-parent':result=import_parent(args.source,args.output)
    elif args.command=='chain':return chain(args.output,args.workers,args.parent)
    else:
        spec=load_stage(args.stage,args.config)
        if args.command=='train':
            for name in ('population','generations','workers'):
                if getattr(args,name) is not None:spec['training'][name]=getattr(args,name)
            return train(spec,args.output,args.parent)
        if args.command=='evaluate':
            result=evaluate(spec,args.genome,args.workers)
            if args.output:args.output.parent.mkdir(parents=True,exist_ok=True);write_json(args.output,result)
        else:
            result=dict(stage=args.stage,free_genes=make_genome(spec['configuration']).size,
                training=spec['training'],commands=make_genome(spec['configuration']).specification,
                banks={k:len(v) for k,v in make_banks(spec['configuration']).items()})
    print(json.dumps(result,indent=2));return result


if __name__=='__main__':main()

"""Independent hyperparameter searches; choose by validation and repeat winner."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tqdm import tqdm
from .experiment import ROOT,load_inputs,read,write_csv,source_hashes,repeat
from .genome import file_hash,write_json


def grid(spec):
    for key in ('populations','generations'):
        a=spec['sweep'][key]
        if not a or len(set(a))!=len(a) or any(type(v) is not int or v<(3 if key=='populations' else 1) for v in a):
            raise ValueError(f'Invalid sweep.{key}')
    return [dict(run=f'G{g}/N{n}',population=n,generations=g)
            for g in spec['sweep']['generations'] for n in spec['sweep']['populations']]


def sweep(config,output,genome_path=None,jobs=1,workers=1,plan_only=False,resume=False):
    if jobs<1 or workers<1:raise ValueError('jobs and workers must be positive')
    spec,parent,_,_,_=load_inputs(config,genome_path);plan=grid(spec)
    if plan_only:return dict(searches=len(plan),runs=plan)
    root=Path(output).resolve();hashes=source_hashes()
    inputs=dict(runs=plan,sources=hashes,parent_sha256=file_hash(parent),configuration=spec)
    if resume and root.exists():
        if read(root/'plan.json')!=inputs:raise ValueError('Resume inputs or sources changed')
    else:
        root.mkdir(parents=True,exist_ok=False);(root/'logs').mkdir()
        write_json(root/'plan.json',inputs);write_json(root/'config.json',spec)
        shutil.copy2(parent,root/'parent_genome.json')
    completed={}
    def result_row(item):
        result=read(root/item['run']/'result.json')
        return dict(**item,validation_fitness=result['validation_fitness'],
                    test_fitness=result['banks']['test']['fitness'],test_success=result['banks']['test']['successes'])
    for i,item in enumerate(plan):
        run=root/item['run']
        if (run/'result.json').exists():
            p=read(run/'provenance.json')
            expected=deepcopy(spec);expected['training'].update(population=item['population'],generations=item['generations'])
            if p['sources']!=hashes or read(run/'config.json')!=expected or file_hash(run/'parent_genome.json')!=file_hash(parent):
                raise ValueError(f'Completed run changed: {run}')
            completed[i]=result_row(item)
        elif run.exists():
            raise ValueError(f'Incomplete run {run}: move it outside this sweep before --resume')
    state=dict(status='running',completed=len(completed),total=len(plan));write_json(root/'status.json',state)
    def launch(i,item):
        command=[sys.executable,'-m','src.experiment','train','--config',str(root/'config.json'),
                 '--genome',str(root/'parent_genome.json'),'--output',str(root/item['run']),
                 '--population',str(item['population']),'--generations',str(item['generations']),'--workers',str(workers)]
        env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
        with (root/'logs'/f'{i:03d}.log').open('w') as stream:
            subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        if source_hashes()!=hashes:raise ValueError('Sources changed during sweep')
        return result_row(item)
    try:
        with tqdm(total=len(plan),initial=len(completed),desc='Sweep runs') as bar,ThreadPoolExecutor(jobs) as pool:
            futures={pool.submit(launch,i,item):i for i,item in enumerate(plan) if i not in completed}
            for f in as_completed(futures):
                try:completed[futures[f]]=f.result()
                except BaseException:
                    for pending in futures:pending.cancel()
                    raise
                rows=[completed[i] for i in sorted(completed)]
                write_csv(root/'summary.csv',rows);state['completed']=len(rows);write_json(root/'status.json',state);bar.update(1)
        winner=max([completed[i] for i in sorted(completed)],key=lambda r:r['validation_fitness'])
        state.update(status='repeating',selected=winner);write_json(root/'status.json',state)
        if resume and (root/'repeat/reproducibility.json').exists():audit=read(root/'repeat/reproducibility.json')
        else:audit=repeat(root/winner['run'],root/'repeat',workers)
        shutil.copy2(root/'repeat/best_genome.json',root/'best_genome.json')
        state.update(status='completed',repeat=audit,test_used_for_selection=False)
    except BaseException as error:
        state.update(status='failed',error=repr(error));raise
    finally:write_json(root/'status.json',state)
    return state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/experiment.json');p.add_argument('--genome',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--jobs',type=int,default=1);p.add_argument('--workers',type=int,default=1)
    p.add_argument('--plan-only',action='store_true');p.add_argument('--resume',action='store_true')
    a=p.parse_args();print(json.dumps(sweep(a.config,a.output,a.genome,a.jobs,a.workers,a.plan_only,a.resume),indent=2))


if __name__=='__main__':main()

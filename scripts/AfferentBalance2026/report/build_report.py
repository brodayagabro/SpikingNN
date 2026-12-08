"""Build the current A/B/C report; --refresh verifies and extracts retained runs.

Default builds use the compact data snapshot, without training archives.
--refresh re-evaluates published genomes, checks archived metrics bit for bit,
and records source hashes. It never trains, selects or modifies a controller.
"""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/'topubsrc'
sys.path.insert(0, str(SOURCE))
DATA = HERE/'data/current.json.gz'
EXPERIMENTS = ('A_balance', 'B_balance', 'C_setpoint')
GENOMES = {
    'A_balance': ['01_small_angles.json', '02_angles20.json', '03_angles50.json'],
    'B_balance': ['02_angles20.json', '03_angles50.json'],
    'C_setpoint': ['02_angles10.json', '03_angles20.json', '04_angles30.json', '05_angles40.json', '06_angles50.json'],
}


def read(path):
    path=Path(path)
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if Path(path).suffix=='.gz':
        content=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
        Path(path).write_bytes(gzip.compress(content,mtime=0))
    else:
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def summary(metrics, fitness):
    m = np.asarray(metrics)
    return dict(fitness=float(fitness), cases=len(m), success=int(m[:, 5].sum()),
        completed=int((m[:, 1] >= 10).sum()), late_rmse_deg=float(np.rad2deg(m[:, 7]).mean()),
        rates_mean=m[:, 11:13].mean(axis=0).tolist(), rates_max=m[:, 11:13].max(axis=0).tolist(),
        both_active=int(np.all(m[:, 9:11] > 0, axis=1).sum()))


def refresh(runs, workers):
    import numba
    import model
    from A_balance.src import experiment as a
    from B_balance.src import experiment as b
    from C_setpoint.src import experiment as c
    numba.set_num_threads(workers)
    data = dict(schema='current_abc_report_v1', fitness_version=model.FITNESS_VERSION,
        metric_columns=list(model.METRIC_COLUMNS), stages=[], sources={},
        environment=dict(python=sys.version.split()[0], numpy=np.__version__, numba=numba.__version__),
        checks=dict(fresh_metrics_exact=True, plotted_metrics_exact=True))

    def record(path):
        path = Path(path)
        try:
            name = str(path.relative_to(HERE.parent))
        except ValueError:
            name = str(path)
        data['sources'][name] = sha(path)
        return name

    for path in [SOURCE/'model.py', SOURCE/'genome.py', SOURCE/'evolution.py',
                 *[SOURCE/e/'src/experiment.py' for e in EXPERIMENTS]]:
        record(path)

    entries = []
    for exp, module in zip(EXPERIMENTS, (a, b, c)):
        for i, filename in enumerate(GENOMES[exp], 1):
            config = SOURCE/exp/'configs'/f'stage{i}.json'
            root = runs/exp/('reproduction_20261125' if exp == 'A_balance' else 'chain_20261126')
            run = root/f'stage{i}'
            if exp != 'A_balance':
                run /= 'repeat'
            entries.append((exp, i, config, SOURCE/exp/'genomes'/filename, run, module))
    mt = runs/'C_setpoint/muscle_times_20261127'
    entries.append(('C_setpoint', 6, SOURCE/'C_setpoint/configs/muscle_times.json',
                    SOURCE/'C_setpoint/genomes/07_muscle_times.json', mt/'repeat', c))

    for exp, stage, config, genome_path, run, module in entries:
        spec = read(config)
        genome, unit = module.load_solution(genome_path)
        config_data = genome.controller.data
        banks = module.make_banks(config_data)
        result = read(run/'result.json')
        row = dict(id=f'{exp[0]}{stage}' if stage < 6 else 'Cτ', experiment=exp,
            stage=stage, config=record(config), genome=record(genome_path), run=str(run.relative_to(runs)),
            training=read(run/'training.json'), sweep=spec['sweep'], simulation=config_data['simulation'],
            fitness=config_data['fitness'], selected_generation=result['selected_generation'],
            physical=read(genome_path)['physical'], statistics={}, metrics={},
            parameter_names=read(genome_path)['names'],
            initial_population='one exact parent; reflected Gaussian sigma=0.1; last floor(M/4) uniform',
            configuration=config_data)
        record(run/'result.json')
        record(run/'training.json')
        with np.load(run/'training/cases.npz') as saved_banks:
            for name, cases in banks.items():
                np.testing.assert_array_equal(cases, saved_banks[name])
        record(run/'training/cases.npz')
        files = dict(training='selected_training.npz', validation='training/selected_validation.npz', test='test_metrics.npz')
        for name, file in files.items():
            scores, metrics = model.evaluate_population(genome, unit[None], banks[name], 10.)
            metrics = metrics[0]
            with np.load(run/file) as saved:
                np.testing.assert_array_equal(metrics, saved['metrics'].reshape(-1, 13))
                np.testing.assert_array_equal(scores, saved['scores'].reshape(-1))
            reference = spec.get('reference', {}).get('metrics', {}).get(file)
            if reference:
                assert hashlib.sha256(metrics.tobytes()).hexdigest() == reference, (exp, stage, file)
            record(run/file)
            row['statistics'][name] = summary(metrics, scores[0])
            row['metrics'][name] = metrics.tolist()
        for name, file in [('history', 'training/history.csv'), ('validation_history', 'training/validation_history.csv')]:
            record(run/file)
            with (run/file).open() as stream:
                row[name] = [{k: float(v) for k, v in d.items() if k != 'elapsed_s'} for d in csv.DictReader(stream)]
        row['test_cases'] = banks['test'].tolist()
        # Ten examples fixed by index, independent of success or trajectory appearance.
        indices = np.linspace(0, len(banks['test'])-1, 10, dtype=int)
        row['test_indices'] = indices.tolist()
        row['traces'] = []
        physical, command = genome.decode(unit)
        currents = genome.currents(command, banks['test'])
        for index in indices:
            metrics, trace = model.simulate(physical, banks['test'][index], genome.controller.mechanics,
                currents=currents[index], duration_s=10, fitness_window_s=2, settle_angle_deg=5, stride=100)
            np.testing.assert_array_equal(metrics, np.asarray(row['metrics']['test'])[index])
            row['traces'].append(trace[:, :3].tolist())
        if row['id'] == 'B2':
            index = int(indices[0])
            metrics, trace = model.simulate(physical, banks['test'][index], genome.controller.mechanics,
                currents=currents[index], duration_s=10, fitness_window_s=2, settle_angle_deg=5, stride=1)
            np.testing.assert_array_equal(metrics, np.asarray(row['metrics']['test'])[index])
            data['activity'] = dict(case_index=index, case=banks['test'][index].tolist(),
                overview=trace[::100, :19].tolist(), membrane=trace[trace[:, 0] >= 9.7, :7].tolist())
        data['stages'].append(row)
        print(f"Verified {row['id']}: {row['statistics']['test']['success']}/{len(banks['test'])} test cases", flush=True)

    comp = mt/'tau120/comparison.json'
    data['tau120'] = read(comp)
    record(comp)
    original = read(SOURCE/'C_setpoint/genomes/07_muscle_times.json')
    variant = mt/'tau120/genome_tau120.json'
    modified = read(variant)
    indices = [19,20,26,27]
    p, q = np.array(original['physical']), np.array(modified['physical'])
    np.testing.assert_array_equal(np.delete(p,indices),np.delete(q,indices))
    np.testing.assert_array_equal(q[indices],np.full(4,120.))
    write(HERE/'data/tau120_genome.json',modified)
    data['tau120']['traces'] = []
    genome, unit = c.load_solution(variant)
    banks = c.make_banks(genome.controller.data)
    physical, command = genome.decode(unit)
    currents = genome.currents(command,banks['test'])
    for name, cases in banks.items():
        scores, metrics = model.evaluate_population(genome,unit[None],cases,10.)
        expected = data['tau120']['reports']['tau120'][name]
        assert float(scores[0]) == expected['fitness']
        assert int(metrics[0,:,5].sum()) == expected['success']
    for index in data['stages'][-1]['test_indices']:
        _, trace = model.simulate(physical,banks['test'][index],genome.controller.mechanics,
            currents=currents[index],duration_s=10,fitness_window_s=2,settle_angle_deg=5,stride=100)
        data['tau120']['traces'].append(trace[:,:3].tolist())
    record(variant)
    data['repeats'] = {}
    for name,path in [('A',runs/'A_balance/reproduction_20261125/status.json'),
                      ('B',runs/'B_balance/chain_20261126/status.json'),
                      ('C',runs/'C_setpoint/chain_20261126/full_repeat/status.json'),
                      ('Cτ',mt/'reproducibility.json')]:
        value = read(path)
        data['repeats'][name] = dict(source=record(path), status=value['status'])
        if name == 'B':
            assert all(s['repeat']['status']=='passed' for s in value['stages'])
            data['repeats'][name]['stages'] = [s['repeat'] for s in value['stages']]
        elif 'stages' in value:
            data['repeats'][name]['stages'] = [{k:v for k,v in s.items() if k in
                ('stage','status','exact_genomes','exact_arrays','parent_is_fresh_predecessor')} for s in value['stages']]
        else:
            data['repeats'][name]['detail'] = value
    # Keep full-resolution metrics for every bank, but trajectories only for figures.
    for row in data['stages']:
        if row['id'] not in ('A3','B2','C2','C5','Cτ'):
            row.pop('traces')
    write(DATA,data)
    return data


def plot_figures(data):
    plt.rcParams.update({'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.grid':True, 'grid.alpha':.18, 'savefig.dpi':160})
    out=HERE/'figures';out.mkdir(exist_ok=True)
    rows={d['id']:d for d in data['stages']}

    def save(fig,name):
        fig.savefig(out/f'{name}.png',bbox_inches='tight')
        fig.savefig(out/f'{name}.pdf',bbox_inches='tight')
        plt.close(fig)

    def dynamics(ax_time, ax_phase, row):
        for j,(index,values) in enumerate(zip(row['test_indices'],row['traces'])):
            trace=np.array(values);target=row['test_cases'][index][0]
            error=np.rad2deg(trace[:,1]-target)
            color=plt.cm.viridis(j/9)
            ax_time.plot(trace[:,0],error,lw=.8,color=color)
            ax_phase.plot(error,trace[:,2],lw=.8,color=color)
            ax_phase.plot(error[0],trace[0,2],'o',ms=3,color=color)
        ax_time.axhspan(-5,5,color='grey',alpha=.12);ax_time.set(xlabel='t, s',ylabel='θ − target, deg',title=f"{row['id']}: 10 test conditions")
        ax_phase.axvspan(-5,5,color='grey',alpha=.12);ax_phase.set(xlabel='θ − target, deg',ylabel='ω, rad/s',title='Phase portrait; dots = initial states')

    fig,axes=plt.subplots(2,3,figsize=(12,6),layout='constrained')
    ax=axes[0,0];ax.set_aspect('equal');ax.grid(False)
    theta=np.deg2rad(22);pivot=np.array([0.,0.]);tip=np.array([.3*np.sin(theta),.3*np.cos(theta)])
    attach=tip/6
    ax.plot([0,tip[0]],[0,tip[1]],color='black',lw=4)
    for x,color,label in [(.2,'tab:blue','F'),(-.2,'tab:orange','E')]:
        ax.plot([x,attach[0]],[0,attach[1]],color=color,lw=3,label=label)
        ax.plot(x,0,'s',color=color)
    ax.plot(*pivot,'ko');ax.axvline(0,color='grey',ls='--',lw=.7)
    ax.set(xlim=(-.24,.24),ylim=(-.03,.34),title='(a) One degree of freedom',xlabel='x, m',ylabel='y, m');ax.legend()
    ax=axes[0,1];ax.axis('off')
    ax.text(.5,.8,'2 spiking neurons → 2 muscles',ha='center',bbox=dict(boxstyle='round',fc='#e5eef7'))
    ax.text(.5,.48,'Limb: θ, ω → length, velocity, force',ha='center',bbox=dict(boxstyle='round',fc='#eee'))
    ax.text(.5,.16,'Ia / II / Ib → 12 feedback weights',ha='center',bbox=dict(boxstyle='round',fc='#e8f1e3'))
    ax.annotate('',(.5,.6),(.5,.73),arrowprops=dict(arrowstyle='->'))
    ax.annotate('',(.5,.28),(.5,.41),arrowprops=dict(arrowstyle='->'))
    ax.annotate('',(.13,.80),(.13,.16),arrowprops=dict(arrowstyle='->',connectionstyle='arc3,rad=-.35'))
    ax.text(.5,.98,'(b) Closed sensory feedback',ha='center')
    ov=np.array(data['activity']['overview']);mem=np.array(data['activity']['membrane'])
    for col,label in [(5,'F'),(6,'E')]:axes[0,2].plot(mem[:,0],mem[:,col],label=label,lw=.75)
    axes[0,2].set(title='(c) B2: membrane potential',xlabel='t, s',ylabel='mV');axes[0,2].legend()
    for col,label in [(3,'F'),(4,'E')]:axes[1,0].plot(ov[:,0],ov[:,col],label=label)
    axes[1,0].set(title='(d) Muscle force',xlabel='t, s',ylabel='N');axes[1,0].legend()
    for col,label in [(17,'F'),(18,'E')]:axes[1,1].plot(ov[:,0],ov[:,col],label=label)
    axes[1,1].set(title='(e) Muscle activation',xlabel='t, s');axes[1,1].legend()
    for col,label in enumerate(['Ia F','II F','Ib F','Ia E','II E','Ib E'],11):axes[1,2].plot(ov[:,0],ov[:,col],label=label,lw=.8)
    axes[1,2].set(title='(f) Afferents',xlabel='t, s',ylabel='model units',yscale='symlog');axes[1,2].legend(ncol=2,fontsize=7)
    save(fig,'01_model')

    fig,axes=plt.subplots(1,3,figsize=(12,3.4),layout='constrained')
    for ax,exp in zip(axes,EXPERIMENTS):
        for row in data['stages']:
            if row['experiment']!=exp:continue
            h=row['history'];v=row['validation_history']
            line,=ax.plot([d['generation'] for d in h],[d['best_fitness'] for d in h],label=row['id'])
            ax.plot([d['generation'] for d in v],[d['selected_fitness'] for d in v],'--',color=line.get_color(),lw=.9)
        ax.set(title=exp[0],xlabel='Generation',ylabel='Fitness',ylim=(-.12,1.04));ax.legend(fontsize=8)
    save(fig,'02_learning')

    fig,axes=plt.subplots(2,2,figsize=(11,6),layout='constrained')
    for aa, key in zip(axes,['A3','B2']):dynamics(*aa,rows[key])
    save(fig,'03_balance')

    fig,axes=plt.subplots(1,2,figsize=(11,3.4),layout='constrained')
    for key in ['C1','C2','C3','C4','C5','Cτ']:
        row=rows[key];cases=np.array(row['test_cases']);metrics=np.array(row['metrics']['test'])
        targets=np.unique(cases[:,0]);angle=np.rad2deg(targets)
        axes[0].plot(angle,[100*metrics[cases[:,0]==t,5].mean() for t in targets],'-o',ms=3,label=key)
        axes[1].plot(angle,[metrics[cases[:,0]==t,11:13].mean() for t in targets],'-o',ms=3,label=key)
    axes[0].set(xlabel='Target, deg',ylabel='Successful test cases, %',ylim=(-5,105),title='(a) Per-target success');axes[0].legend(ncol=2)
    axes[1].set(xlabel='Target, deg',ylabel='Mean of F/E rates, Hz',title='(b) Final 8–10 s');axes[1].axhline(50,color='black',ls='--',lw=.8)
    save(fig,'04_setpoint_coverage')

    fig,axes=plt.subplots(2,2,figsize=(11,6),layout='constrained')
    for aa,key in zip(axes,['C2','C5']):dynamics(*aa,rows[key])
    save(fig,'05_setpoint_dynamics')

    fig,axes=plt.subplots(2,2,figsize=(11,6),layout='constrained')
    labels=['C5 fixed','Cτ selected','120 ms']
    stats=[rows['C5']['statistics']['test'],rows['Cτ']['statistics']['test']]
    tau=data['tau120']['reports']['tau120']['test']
    stats.append(dict(fitness=tau['fitness'],success=tau['success'],cases=tau['cases']))
    axes[0,0].bar(labels,[d['fitness'] for d in stats],color=['#577da2','#489376','#b96a60'])
    axes[0,0].set(title='(a) Test fitness')
    axes[0,1].bar(labels,[100*d['success']/d['cases'] for d in stats],color=['#577da2','#489376','#b96a60'])
    axes[0,1].set(title='(b) Strict success',ylabel='%',ylim=(0,100))
    for j,key in enumerate(['C5','Cτ']):
        axes[1,0].plot(np.arange(4),np.array(rows[key]['physical'])[[19,20,26,27]],'-o',label=key)
    axes[1,0].axhline(120,ls='--',color='#b96a60',label='manual 120 ms')
    axes[1,0].set(xticks=range(4),xticklabels=['τc F','τ1 F','τc E','τ1 E'],ylabel='ms',title='(c) Four muscle times');axes[1,0].legend()
    row=rows['Cτ'];target=row['test_cases'][row['test_indices'][-1]][0]
    for trace,label in [(row['traces'][-1],'selected'),(data['tau120']['traces'][-1],'120 ms')]:
        trace=np.array(trace);axes[1,1].plot(trace[:,0],np.rad2deg(trace[:,1]-target),label=label)
    axes[1,1].set(title=f"(d) Same test case #{row['test_indices'][-1]}",xlabel='t, s',ylabel='θ − target, deg');axes[1,1].legend()
    save(fig,'06_muscle_times')


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
        ['| '+' | '.join(map(str,row))+' |' for row in rows])


def render(data):
    def stat(d):return f"{d['fitness']:.6f}; {d['success']}/{d['cases']}"
    stages=data['stages']
    results=table(['Этап','M × G (отбор g)','Train: F; успех','Validation: F; успех','Test: F; успех'],[
        [r['id'],f"{r['training']['population']} × {r['training']['generations']} ({r['selected_generation']})",
         *[stat(r['statistics'][n]) for n in ('training','validation','test')]] for r in stages])
    activity=table(['Этап','RMSE, °','Средние F/E, Гц','Максимумы F/E, Гц','Оба активны'],[
        [r['id'],f"{r['statistics']['test']['late_rmse_deg']:.3f}",
         '/'.join(f'{x:.2f}' for x in r['statistics']['test']['rates_mean']),
         '/'.join(f'{x:.1f}' for x in r['statistics']['test']['rates_max']),
         f"{r['statistics']['test']['both_active']}/{r['statistics']['test']['cases']}"] for r in stages])
    inputs=table(['Этап','θ₀; ω₀','Эпизодов train / val / test','Seed банка train','Seed банка val','Seed банка test'],[
        [r['id'],f"±{r['simulation']['initial_conditions']['angle_range_deg'][1]:g}°; ±{r['simulation']['initial_conditions']['speed_range_rad_s'][1]:g}",
         '/'.join(str(r['statistics'][n]['cases']) for n in ('training','validation','test')),
         *[r['simulation']['bank_seeds'][n] for n in ('training','validation','test')]]
        for r in stages])
    source=(HERE/'report_template.md').read_text()
    for key,value in [('RESULTS',results),('ACTIVITY',activity),('BANKS',inputs)]:source=source.replace('{{'+key+'}}',value)
    assert '{{' not in source
    (HERE/'REPORT.md').write_text(source)
    appendix=['# Приложение: геномы и границы параметров\n',
        'Числа в таблицах округлены до восьми значащих цифр. Полная точность, шкалы, '
        'mutable и происхождение сохранены в указанных JSON. Размер M — число особей; '
        'N в таблицах — усиление мышцы. Времена приведены в миллисекундах.\n']
    for exp in EXPERIMENTS:
        appendix.append(f'## {exp}\n')
        rows=[r for r in stages if r['experiment']==exp]
        for row in rows:
            path=row['genome']
            appendix.append(f"- {row['id']}: [{Path(path).name}](../{path}); SHA-256 `{data['sources'][path]}`.\n")
        appendix.append('\n'+table(['Параметр']+[r['id'] for r in rows],[
            [name]+[f"{r['physical'][i]:.8g}" for r in rows]
            for i,name in enumerate(rows[0]['parameter_names'])])+'\n')
    appendix.append('## Границы основного поиска\n')
    configs=[next(r for r in stages if r['experiment']==exp)['configuration'] for exp in EXPERIMENTS]
    bounds=[]
    for i,field in enumerate(configs[0]['parameters']):
        values=[]
        for cfg in configs:
            p=cfg['parameters'][i]
            values.append(f"[{p.get('minimum',p['value']):g}; {p.get('maximum',p['value']):g}]" if p['mutable'] else f"fixed {p['value']:g}")
        bounds.append([field['name'],field.get('scale','fixed'),*values])
    appendix.append(table(['Поле','Шкала','A','B','C'],bounds))
    appendix.append('\n\nВ C дополнительно восемь кубических коэффициентов в [−1000; 1000]. '
        'В Cτ изменяемы только индексы 19, 20, 26, 27: [50; 250] мс, линейная шкала. '
        'Округление границ в таблице не отменяет строгие ограничения P01/P10 < 0,1 '
        'и w < 0,1 в B/C: в JSON используется ближайшее меньшее число float64. '
        'Ручной вариант [tau120_genome.json](data/tau120_genome.json) не является результатом обучения.\n')
    (HERE/'APPENDIX_PARAMETERS.md').write_text('\n'.join(appendix))
    provenance=dict(schema=data['schema'],fitness_version=data['fitness_version'],
        sources=data['sources'],data_sha256=sha(DATA),builder_sha256=sha(Path(__file__)),
        template_sha256=sha(HERE/'report_template.md'),checks=data['checks'],repeats=data['repeats'],
        report_sources={name:sha(HERE/name) for name in ('references.bib','build_pdf.py','pdf_header.tex')},
        documents={name:sha(HERE/name) for name in ('REPORT.md','APPENDIX_PARAMETERS.md')},
        rendering_environment=dict(python=sys.version.split()[0],numpy=np.__version__,matplotlib=matplotlib.__version__),
        figures={p.name:sha(p) for p in sorted((HERE/'figures').glob('*.png'))})
    write(HERE/'manifest.json',provenance)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh',action='store_true',help='Read retained runs and re-evaluate all published genomes')
    parser.add_argument('--runs-root',type=Path,default=SOURCE/'results')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--pdf',action='store_true')
    args=parser.parse_args(argv)
    if args.workers<1:parser.error('--workers must be positive')
    data=refresh(args.runs_root,args.workers) if args.refresh else read(DATA)
    plot_figures(data)
    render(data)
    if args.pdf:
        from build_pdf import build
        build()
    print('Built REPORT.md, APPENDIX_PARAMETERS.md, six figures and manifest.json')


if __name__=='__main__':
    main()

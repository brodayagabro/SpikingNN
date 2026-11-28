"""Cubic commands, target tracking and subsystem dynamics for ten fixed test cases.

Case selection depends only on target/initial-state ranks, never on success.
Phase portraits use angle error so different equilibria share the origin.
"""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import detrend, find_peaks, periodogram

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from C_setpoint.src.experiment import (ROOT, GENOMES, STAGES, load_stage,
    make_banks, exact_center, make_genome, load_solution)
from genome import file_hash, write_json
from model import simulate, evaluate_population


def muscle_frequency(force, fs=10000., minimum_span=1e-6, prominence_fraction=.1, minimum_peaks=3):
    """Estimate force cycles from peaks; flat or under-observed signals are missing.

    Require three peaks, prominence >=10% of the 5--95% amplitude range.
    An independent detrended Hann spectrum reports its dominant frequency.
    This is force oscillation frequency, not the neuronal spike frequency.
    """
    x = np.asarray(force, dtype=float)
    if x.ndim != 1 or len(x) < 3 or not np.isfinite(x).all() or not np.isfinite(fs) or fs <= 0:
        raise ValueError('force must be a finite vector; fs must be positive')
    if minimum_span <= 0 or not 0 < prominence_fraction < 1 or minimum_peaks < 3:
        raise ValueError('Invalid force-frequency detection settings')
    span = float(np.ptp(x))
    row = dict(mean_force_N=float(x.mean()), force_min_N=float(x.min()), force_max_N=float(x.max()),
        force_span_N=span, significant_peaks=0, peak_frequency_hz=None, dominant_hz=None,
        spectral_resolution_hz=float(fs/len(x)), peak_spectral_agreement=None,
        oscillation_status='flat_or_linear_drift')
    if span < minimum_span or np.ptp(detrend(x, type='linear')) < minimum_span:
        return row
    f, power = periodogram(x, fs=fs, window='hann', detrend='linear')
    dominant = float(f[np.argmax(power[1:])+1]); row['dominant_hz'] = dominant
    peaks, _ = find_peaks(x, prominence=max(minimum_span, prominence_fraction*float(np.ptp(np.percentile(x, [5,95])))))
    row['significant_peaks'] = len(peaks)
    if len(peaks) < minimum_peaks:
        row['oscillation_status'] = 'fewer_than_three_significant_peaks'
        return row
    frequency = float((len(peaks)-1)*fs/(peaks[-1]-peaks[0]))
    row.update(peak_frequency_hz=frequency, oscillation_status='measured',
               peak_spectral_agreement=bool(abs(frequency-dominant) <= max(row['spectral_resolution_hz'], .2*dominant)))
    return row


def choose_test_cases(cases):
    if len(cases) < 10:
        raise ValueError('Need at least ten test cases')
    targets=np.unique(cases[:,0])
    ranks=np.rint(np.linspace(0,len(targets)-1,10)).astype(int)
    zero=np.flatnonzero(targets==0.)
    if len(zero) and zero[0] not in ranks:ranks[np.argmin(abs(ranks-zero[0]))]=zero[0]
    ranks.sort();indices=[]
    for i,rank in enumerate(ranks):
        group=np.flatnonzero(cases[:,0]==targets[rank])
        group=group[np.argsort(cases[group,1],kind='stable')]
        indices.append(group[round((1-i/9)*(len(group)-1))])
    return np.asarray(indices,dtype=int)


def dynamics(stage, path, output, pdf=False):
    spec = load_stage(stage)
    genome = make_genome(spec['configuration'])
    unit = exact_center(genome, load_solution(path))
    cases = make_banks(spec['configuration'])['test']
    sim = spec['configuration']['simulation']
    _, expected = evaluate_population(genome, unit[None], cases, sim['duration_s'])
    physical, command = genome.decode(unit)
    currents=genome.currents(command,cases)
    indices = choose_test_cases(cases)
    fig, axes = plt.subplots(4, 2, figsize=(13, 15), layout='constrained')
    colors = plt.cm.viridis(np.linspace(.05, .95, len(indices)))
    for color, index in zip(colors, indices):
        metrics, trace = simulate(physical, cases[index], genome.controller.mechanics,
            currents=currents[index],
            duration_s=sim['duration_s'], fitness_window_s=sim['fitness_window_s'],
            settle_angle_deg=sim['settle_angle_deg'], stride=1)
        np.testing.assert_array_equal(metrics, expected[0, index])
        times, theta = trace[:, 0], np.degrees(trace[:, 1])
        target=np.degrees(cases[index,0]);error=theta-target
        label=f'target {target:+.1f}°, start {np.degrees(cases[index,1]):+.1f}°'
        axes[0, 0].plot(error[::10], trace[::10, 2], color=color, lw=1)
        axes[0, 0].scatter(error[0], trace[0, 2], color=color, s=18)
        axes[0, 1].plot(times[::10], error[::10], color=color, lw=1, label=label)
        axes[1,0].plot(times[::10],theta[::10],color=color,lw=1)
        axes[1,0].axhline(target,color=color,lw=.6,ls='--',alpha=.6)
    # The largest selected target, independently of performance.
    index = int(indices[-1])
    late = times > sim['duration_s']-sim['fitness_window_s']+1e-12
    np.testing.assert_array_equal((trace[late, 19:21] > 0).sum(axis=0), metrics[9:11])
    for i, color, label in [(0, '#2166ac', 'Flexor'), (1, '#b2182b', 'Extensor')]:
        axes[2, 0].plot(times[::10], trace[::10, 3+i], color=color, lw=1, label=label)
        axes[2, 1].plot(times[late], trace[late, 5+i], color=color, lw=.7,
                        label=f'{label}: {metrics[11+i]:g} Hz')
        axes[3, 1].plot(times[::10], trace[::10, 9+i], color=color, lw=1, label=label)
    for col, label in zip(range(11, 17), ('Ia F', 'II F', 'Ib F', 'Ia E', 'II E', 'Ib E')):
        axes[3, 0].plot(times[::10], trace[::10, col], lw=.9, label=label)
    domain=max(abs(genome.targets))
    target_grid=np.linspace(-domain,domain,201)
    command_cases=np.zeros((len(target_grid),5));command_cases[:,0]=np.deg2rad(target_grid)
    curve=genome.currents(command,command_cases)
    anchors=np.zeros((len(genome.targets),5));anchors[:,0]=np.deg2rad(genome.targets)
    for i,color,label in [(0,'#2166ac','Flexor'),(1,'#b2182b','Extensor')]:
        axes[1,1].plot(target_grid,curve[:,i],color=color,label=label)
        axes[1,1].scatter(genome.targets,genome.currents(command,anchors)[:,i],color=color,s=18)
    axes[0, 0].set(title='Error phase portrait: 10 test cases', xlabel='Angle minus target, deg', ylabel='Angular velocity, rad/s')
    axes[0, 1].set(title='Tracking error: the same 10 test cases', xlabel='Time, s', ylabel='Angle minus target, deg')
    axes[0, 1].axhspan(-sim['settle_angle_deg'], sim['settle_angle_deg'], color='grey', alpha=.12)
    axes[0, 1].legend(fontsize=7, ncol=2)
    axes[1,0].set(title='Absolute angle; dashed lines are targets',xlabel='Time, s',ylabel='Angle, deg')
    axes[1,1].set(title='Cubic commands; dots are training targets',xlabel='Target angle, deg',ylabel='Current, model units')
    axes[2, 0].set(title=f'Muscle force: test #{index}', xlabel='Time, s', ylabel='Force, N')
    axes[2, 1].set(title='Neurons: final fitness window', xlabel='Time, s', ylabel='Membrane potential, mV')
    axes[3, 0].set(title=f'Afferent outputs: test #{index}', xlabel='Time, s', ylabel='Model output units')
    axes[3, 1].set(title=f'Muscle calcium: test #{index}', xlabel='Time, s', ylabel='Calcium, model units')
    for ax in axes.flat:
        ax.grid(alpha=.2)
    for ax in [axes[1,1],*axes[2:].flat]:
        ax.legend(fontsize=8, ncol=2)
    fig.suptitle(f'C setpoint — stage {stage}, targets and initial angles ±{domain:g}°\n'
        f'One controller; detailed channels: test #{index}, target {np.degrees(cases[index,0]):+.1f}°', fontsize=14)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output/f'stage{stage}.png', dpi=160)
    if pdf:
        fig.savefig(output/f'stage{stage}.pdf')
    plt.close(fig)
    return dict(stage=stage, genome_sha256=file_hash(path), test_indices=indices.tolist(),
        detailed_case_index=index, detailed_case=cases[index].tolist(),
        selected_cases=cases[indices].tolist(),cubic_coefficients=command.tolist(),
        command_definition=genome.specification,detailed_currents=currents[index].tolist(),
        detailed_late_rate_hz=metrics[11:13].tolist(),
        force_frequency=[muscle_frequency(trace[late, 3+i]) for i in range(2)] if late.sum()>3 else None,
        selected_cases_success=int(expected[0, indices, 5].sum()),
        full_test_success=int(expected[0, :, 5].sum()),
        selection='ten target ranks including zero; reversed initial-angle ranks; no outcome selection')


def learning(chain, output, pdf=False):
    fig, axes = plt.subplots(3, 2, figsize=(12, 12), layout='constrained')
    for stage, ax in zip(STAGES,axes.flat):
        run = Path(chain)/f'stage{stage}'
        if (run/'repeat').is_dir():run=run/'repeat'
        run=run/'training'
        with (run/'history.csv').open() as f:
            rows = list(csv.DictReader(f))
        with (run/'validation_history.csv').open() as f:
            val = list(csv.DictReader(f))
        ax.plot([int(r['generation']) for r in rows], [float(r['best_fitness']) for r in rows], lw=1, label='Train maximum')
        ax.step([int(r['generation']) for r in val], [float(r['selected_fitness']) for r in val], where='post', label='Validation incumbent')
        ax.set(title=f'Stage {stage}: ±{10*stage}°', xlabel='Generation', ylabel='Fitness', ylim=(-.15, 1.05))
        ax.grid(alpha=.2); ax.legend(fontsize=8)
    axes.flat[-1].set_visible(False)
    Path(output).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(output)/'learning.png', dpi=160)
    if pdf:
        fig.savefig(Path(output)/'learning.pdf')
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=int, choices=STAGES, help='Omit to plot all five bundled genomes')
    parser.add_argument('--genome', type=Path, help='Requires --stage')
    parser.add_argument('--chain', type=Path, help='Use genomes and learning histories from a new chain')
    parser.add_argument('--output', type=Path, default=ROOT/'figures')
    parser.add_argument('--pdf', action='store_true')
    args = parser.parse_args(argv)
    if args.genome and (args.stage is None or args.chain):
        parser.error('--genome requires --stage and cannot accompany --chain')
    reports = []
    for stage in ([args.stage] if args.stage else STAGES):
        folder=args.chain/f'stage{stage}' if args.chain else None
        if folder and (folder/'repeat').is_dir():folder=folder/'repeat'
        path = args.genome or (folder/'best_genome.json' if folder else ROOT/'genomes'/GENOMES[stage])
        reports.append(dynamics(stage, path, args.output, args.pdf))
    if args.chain:
        learning(args.chain, args.output, args.pdf)
    write_json(args.output/'manifest.json', reports)


if __name__ == '__main__':
    main()

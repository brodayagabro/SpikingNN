"""Trajectory and subsystem figures for one self-contained D genome."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from .genome import load_solution,write_json,file_hash
from .trajectory import replay,METRIC_COLUMNS,DT_S
from .dynamics import TRACE_COLUMNS


def plot_activity(result, title='D trajectory',current_units='nA'):
    """Plot the full motion and a 100 ms voltage detail without decimating spikes."""
    t=result['trace'];ref=result['reference'];commands=result['commands']
    neuron_window=t[:,0]>=max(t[0,0],t[-1,0]-.1)
    fig,ax=plt.subplots(4,2,figsize=(13,13),layout='constrained')
    ax[0,0].plot(t[:,0],np.degrees(ref[:,0]),'k--',label='Target')
    ax[0,0].plot(t[:,0],np.degrees(t[:,1]),label='Limb');ax[0,0].set(ylabel='Angle, deg',title='Tracking')
    ax[0,1].plot(np.degrees(t[:,1]-ref[:,0]),t[:,2]-ref[:,1]);ax[0,1].set(
        xlabel='Angle error, deg',ylabel='Velocity error, rad/s',title='Tracking phase portrait')
    for i,(name,color) in enumerate([('Flexor','#2166ac'),('Extensor','#b2182b')]):
        ax[1,0].plot(t[:,0],t[:,3+i],color=color,label=name)
        ax[1,1].plot(t[neuron_window,0],t[neuron_window,5+i],color=color,lw=.7,label=name)
        ax[2,0].plot(t[:,0],t[:,9+i],color=color,label=name)
        ax[2,1].plot(t[:,0],commands[:,i],color=color,label=f'{name} applied')
        ax[2,1].plot(t[:,0],commands[:,i+2],color=color,ls='--',alpha=.6,label=f'{name} requested')
        for k,receptor in enumerate(('Ia','II','Ib')):
            ax[3,i].plot(t[:,0],t[:,11+3*i+k],label=receptor)
    for axis,panel_title,ylabel in [(ax[1,0],'Muscle forces','N'),(ax[1,1],'Neurons: last 100 ms','mV'),
                              (ax[2,0],'Calcium','Model units'),(ax[2,1],'Command currents',current_units),
                              (ax[3,0],'Flexor afferents','Model units'),(ax[3,1],'Extensor afferents','Model units')]:
        axis.set(title=panel_title,ylabel=ylabel)
    for axis in ax.flat:
        if axis is not ax[0,1]:axis.set_xlabel('Time, s')
        axis.grid(alpha=.2)
        if axis.get_legend_handles_labels()[0]:axis.legend(fontsize=8,ncol=2)
    fig.suptitle(title);return fig


def simulate_figure(path,spec,output,tau_s=None):
    cfg,p,c,saved_tau,_=load_solution(path)
    tau=saved_tau if tau_s is None else tau_s
    result=replay(p,c,cfg.mechanics,spec,tau_s=tau,stride=1)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    fig=plot_activity(result,Path(path).name,cfg.data['trajectory'].get('current_units','nA'))
    fig.savefig(output/'activity.png',dpi=140);plt.close(fig)
    np.savez_compressed(output/'activity.npz',**result,trace_columns=TRACE_COLUMNS,metric_columns=METRIC_COLUMNS)
    spikes=(result['trace'][:,19:21]>0).sum(axis=0)
    observed=result['completed']*DT_S
    report=dict(genome_sha256=file_hash(path),case=spec,current_tau_s=tau,
                failure=int(result['failure']),metrics=dict(zip(METRIC_COLUMNS,map(float,result['metrics']))),
                spike_count=spikes.tolist(),mean_observed_rate_hz=(spikes/observed).tolist())
    write_json(output/'summary.json',report);return report

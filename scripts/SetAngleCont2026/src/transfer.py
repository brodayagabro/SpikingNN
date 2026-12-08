"""Convert local, unmodified A/B/C source JSON into a portable D parent.

No A/B/C code is imported. The 52 physical genes and their domains are retained;
C's polynomial is re-expressed from its 50-degree basis in D's 45-degree basis.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
from .genome import TrajectoryGenome,file_hash,write_json
from .trajectory import command_currents


def convert(source,output):
    source,output=Path(source),Path(output)
    if output.exists():raise FileExistsError(output)
    data=json.loads(source.read_text());cfg=deepcopy(data['configuration'])
    original=cfg['experiment']
    if original not in ('A_balance','B_balance','C_setpoint'):raise ValueError('Expected A/B/C source')
    p=np.asarray(data['physical'][:52]);cmd=np.zeros((2,4));error=0.
    if original=='C_setpoint':
        old=np.asarray(data['physical'][52:]).reshape(2,4)
        scale=float(cfg['setpoint']['angle_scale_deg'])
        cmd=old*(45./scale)**np.arange(4)
    for key in ('simulation','setpoint','historical_protocol'):cfg.pop(key,None)
    cfg.update(experiment='D_trajectory',source_experiment=original,
        description='D joint trajectory fine-tuning; inherited physical bounds; constant muscle times',
        trajectory=dict(degree=3,coefficient_bound_nA=1000.,angle_limit_deg=50.,
                        angle_scale_deg=45.,current_units='model units'))
    genome=TrajectoryGenome(cfg)
    # Reusing normalized physical coordinates avoids exp/log round-trip drift.
    unit=np.r_[np.asarray(data['normalized'])[:genome.controller.size],.5+.5*cmd.ravel()/genome.bound]
    actual,coefficients=genome.decode(unit)
    if actual.tobytes()!=p.tobytes():raise ValueError('Physical transfer is not bit-exact')
    if original=='C_setpoint':
        for angle in np.linspace(-50,50,101):
            x=angle/scale
            before=np.array([((row[3]*x+row[2])*x+row[1])*x+row[0] for row in old])
            after=command_currents(coefficients,np.deg2rad(angle))
            np.testing.assert_allclose(after,before,rtol=0,atol=2e-12)
            error=max(error,float(abs(after-before).max()))
    output.parent.mkdir(parents=True,exist_ok=True)
    genome.save(output,unit,current_tau_s=0.,source_experiment=original,
        source_sha256=file_hash(source),physical_genes_byte_identical=True,
        initial_commands='zero' if original!='C_setpoint' else 'same cubic law, converted 50-degree basis to 45-degree basis',
        maximum_command_roundoff=error)
    return dict(source_file=source.name,source_sha256=file_hash(source),
        genome_file=output.name,genome_sha256=file_hash(output),
        source_experiment=original,physical_genes_byte_identical=True,
        free_coordinates=genome.size,maximum_command_roundoff=error)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(convert(args.source,args.output),indent=2))

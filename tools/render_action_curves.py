"""Persist native action panels from completed preview NPZ files, on CPU."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image

from wall_x.model.vga.mot.visualize import ACTION_DIM_NAMES_EE20, render_action_panels


def render_one(path):
    path = Path(path)
    prefix = path.with_name(path.name.removesuffix('_actions.npz'))
    metadata = prefix.with_name(prefix.name+'_sample.json')
    if not metadata.is_file():
        return []
    audit = json.loads(metadata.read_text())
    written = []
    with np.load(path, allow_pickle=False) as arrays:
        variants = [('pred_normalized','truth_normalized','_actions.png',ACTION_DIM_NAMES_EE20)]
        if 'pred_physical' in arrays and 'truth_physical' in arrays:
            names=[name.replace('pos ','delta mm ').replace('grip','grip ratio') for name in ACTION_DIM_NAMES_EE20]
            variants.append(('pred_physical','truth_physical','_actions_physical.png',names))
        for pred_key,truth_key,suffix,names in variants:
            target=prefix.with_name(prefix.name+suffix)
            if target.is_file() and target.stat().st_mtime_ns >= max(path.stat().st_mtime_ns, metadata.stat().st_mtime_ns):
                continue
            pred,truth=arrays[pred_key],arrays[truth_key]
            if pred.shape != truth.shape or pred.shape[-1] != 20 or not np.isfinite(pred).all() or not np.isfinite(truth).all():
                raise ValueError(f'Invalid action values in {path.name}')
            pixels=render_action_panels(pred,truth,chunk_size=32,
                action_is_pad=arrays['action_is_pad'] if 'action_is_pad' in arrays else None,
                action_dof_mask=arrays['action_dof_mask'] if 'action_dof_mask' in arrays else None,
                dim_names=names,title=f"{prefix.name}: {str(audit.get('prompt',''))[:100]}")
            temporary=target.with_name('.'+target.name+'.tmp.png')
            Image.fromarray(pixels).save(temporary)
            temporary.replace(target)
            written.append(str(target))
    return written


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vis-dir',required=True)
    parser.add_argument('--parent-pid',type=int)
    parser.add_argument('--once',action='store_true')
    args=parser.parse_args()
    while args.parent_pid is None or os.getppid() == args.parent_pid:
        for path in sorted(Path(args.vis_dir).glob('step*_row*_actions.npz')):
            try:
                for result in render_one(path):
                    print(json.dumps({'saved':result}),flush=True)
            except Exception as exc:
                if args.once:
                    raise
                print(json.dumps({'retry':path.name,'error':f'{type(exc).__name__}: {exc}'}),flush=True)
        if args.once:
            break
        time.sleep(20)

if __name__=='__main__':
    main()

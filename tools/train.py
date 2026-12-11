"""Check the distributed world before entering the standard FSDP trainer."""
import os
import runpy
import sys


def main():
    expected_raw = os.environ.get('WALLX_EXPECT_WORLD_SIZE')
    actual = int(os.environ.get('WORLD_SIZE', '1'))
    if expected_raw is not None and actual != int(expected_raw):
        raise RuntimeError(f'Distributed world has {actual} ranks; expected {expected_raw}')
    if os.environ.get('RANK', '0') == '0':
        print(f'[world-check] WORLD_SIZE={actual} expected={expected_raw or actual}', flush=True)
    sys.argv = ['wall_x.trainer.fsdp_trainer.train_fsdp'] + sys.argv[1:]
    runpy.run_module('wall_x.trainer.fsdp_trainer.train_fsdp', run_name='__main__')


if __name__ == '__main__':
    main()

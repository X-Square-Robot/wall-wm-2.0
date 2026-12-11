"""Prepare the official Wan2.2 TI2V 5B weights and shared text aliases."""
import argparse
from pathlib import Path
import re


REPOSITORY = 'Wan-AI/Wan2.2-TI2V-5B'


def common_aliases(root):
    root = Path(root)
    model = root / REPOSITORY
    required = ('Wan2.2_VAE.pth', 'models_t5_umt5-xxl-enc-bf16.pth', 'google/umt5-xxl')
    missing = [name for name in required if not (model / name).exists()]
    if missing or not list(model.glob('diffusion_pytorch_model*.safetensors')):
        raise ValueError(f'Incomplete {REPOSITORY} resources; missing {missing} or DiT shards')
    common = root / 'Wan-AI/Wan2.1-T2V-1.3B'
    common.mkdir(parents=True, exist_ok=True)
    for name in ('google', 'models_t5_umt5-xxl-enc-bf16.pth'):
        source, destination = model / name, common / name
        if destination.exists() or destination.is_symlink():
            if destination.resolve() != source.resolve():
                raise ValueError(f'Existing shared resource differs: {destination}')
        else:
            destination.symlink_to(Path('../Wan2.2-TI2V-5B') / name,
                                   target_is_directory=source.is_dir())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-root', required=True)
    parser.add_argument('--revision', help='Immutable official Hugging Face commit SHA')
    parser.add_argument('--aliases-only', action='store_true', help='Use existing files; no network access')
    args = parser.parse_args()
    root = Path(args.model_root).resolve()
    if not args.aliases_only:
        if not args.revision or not re.fullmatch(r'[0-9a-f]{40}', args.revision):
            parser.error('Downloading requires --revision with an explicit 40-character official commit SHA')
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id=REPOSITORY, revision=args.revision, local_dir=root / REPOSITORY,
            allow_patterns=['diffusion_pytorch_model*', 'config.json', 'google/*', 'google/**/*',
                            'Wan2.2_VAE.pth', 'models_t5_umt5-xxl-enc-bf16.pth'],
        )
    common_aliases(root)
    print(root / REPOSITORY)


if __name__ == '__main__':
    main()

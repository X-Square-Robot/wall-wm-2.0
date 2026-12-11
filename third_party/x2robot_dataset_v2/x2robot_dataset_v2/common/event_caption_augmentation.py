"""Text-only augmentation; never use augmented annotations for admission/timing."""
import json
from pathlib import Path

from .caption_utils import _load_instruction_file, normalize_caption_text


class EventCaptionAugmentation:
    def __init__(self, config_path):
        self.config = json.loads(Path(config_path).read_text())
        self.probability = float(self.config['probability'])
        if not 0 <= self.probability <= 1:
            raise ValueError('event augmentation probability must be in [0,1]')

    def apply(self, timeline, info, paths, name, source, rng):
        paths = [paths] if isinstance(paths, str) else (paths or [])
        candidates = []
        # Same-file augmentations are supported as well as optional sidecars.
        candidates.append(info)
        for path in paths:
            for mapping in self.config['path_mappings']:
                prefix = mapping['source_root'].rstrip('/') + '/'
                if path.startswith(prefix):
                    other = mapping['augmentation_root'].rstrip('/') + '/' + path[len(prefix):]
                    record = (_load_instruction_file(other) or {}).get(name)
                    if isinstance(record, dict):
                        candidates.append(record)
        output = []
        for a, b, original in timeline:
            variants = []
            # Exact bounds and original text must match. In particular, never
            # borrow a paraphrase from another annotation revision or a merged
            # event whose boundaries no longer match an individual interval.
            for record in candidates:
                base = record.get(source)
                if not isinstance(base, dict):
                    continue
                for key, text in base.items():
                    try:
                        bounds = tuple(map(int, key.split()))
                    except (ValueError, AttributeError):
                        continue
                    if isinstance(text, list):
                        text = next((v for v in text if isinstance(v, str) and v.strip()), '')
                    if bounds != (a, b) or not isinstance(text, str):
                        continue
                    if normalize_caption_text(text) != normalize_caption_text(original):
                        continue
                    for suffix in ('_augmented', '_aug'):
                        field = record.get(source + suffix)
                        values = field.get(key, []) if isinstance(field, dict) else []
                        values = [values] if isinstance(values, str) else values
                        if not isinstance(values, list):
                            continue
                        for value in values:
                            if isinstance(value, str) and value.strip():
                                value = normalize_caption_text(value)
                                if value != normalize_caption_text(original) and value not in variants:
                                    variants.append(value)
            text = rng.choice(variants) if variants and rng.random() < self.probability else original
            output.append((a, b, text))
        return output

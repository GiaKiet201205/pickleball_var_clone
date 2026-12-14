"""Labels added later for a held-out session must not enter training by default."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np


class ReservedTrainingSourceTests(unittest.TestCase):
    def test_finetuning_rejects_held_out_session_before_creating_dataset(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/72_finetune_indoor_ball.py'
        spec = importlib.util.spec_from_file_location('finetune_reserved_dataset', script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / 'dataset'
            with self.assertRaises(ValueError):
                module.prepare(output, train_sources=['moc_2026-11-12_17-19-03_17-22-03'])
            self.assertFalse(output.exists())

    def test_dataset_cli_excludes_reserved_source_even_after_annotation(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/04_prepare_dataset.py'
        spec = importlib.util.spec_from_file_location('prepare_reserved_dataset', script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            cfg = dict(dataset=dict(val_ratio=.5, seed=42, exclude_from_training=['heldout_session*']),
                cameras={'side': {}}, paths={k: str(root / k) for k in ('frames', 'labels', 'datasets')})
            for folder in ('frames', 'labels'):(root / folder / 'side').mkdir(parents=True)
            for source in ('train_game', 'val_game', 'heldout_session', 'heldout_session_other_clip'):
                name = f'{source}_000001'
                cv2.imwrite(str(root / 'frames/side' / (name + '.jpg')), np.zeros((32, 32, 3), np.uint8))
                (root / 'labels/side' / (name + '.txt')).write_text('0 .5 .5 .1 .1\n')
            with patch.object(module, 'load_config', return_value=cfg), \
                 patch('sys.argv', ['04_prepare_dataset.py', '--name', 'check', '--val-video', 'val_game']), \
                 patch('builtins.print'):
                module.main()
            dataset = root / 'datasets/check'
            manifest = json.loads((dataset / 'split_manifest.json').read_text())
            self.assertEqual(set(manifest['train']), {'train_game'})
            self.assertEqual(set(manifest['val']), {'val_game'})
            self.assertFalse(list(dataset.rglob('*heldout_session*')))
            self.assertTrue((root / 'labels/side/heldout_session_000001.txt').exists())

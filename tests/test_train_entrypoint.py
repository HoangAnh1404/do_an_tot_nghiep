"""Direct VS Code file execution dispatches to the existing training CLI."""
import contextlib
import io
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch


TRAIN_FILE = Path(__file__).resolve().parents[1] / 'src' / 'urbanchange' / 'train.py'


class DirectTrainingEntrypointTests(unittest.TestCase):
    def execute(self, arguments, run_name='__main__'):
        # Full training is intentionally replaced at its boundary: these checks
        # exercise real script imports, argparse and JSON config loading only.
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            try:
                os.chdir(directory)
                with patch.object(sys, 'argv', [str(TRAIN_FILE)] + arguments), \
                        patch('src.urbanchange.train.run_training', return_value={}) as training, \
                        contextlib.redirect_stdout(io.StringIO()) as output:
                    try:
                        runpy.run_path(str(TRAIN_FILE), run_name=run_name)
                    except SystemExit as exit_status:
                        self.assertEqual(exit_status.code, 0)
                    return training.call_args, output.getvalue()
            finally:
                os.chdir(previous)

    def test_direct_file_defaults_to_full_config_from_unrelated_working_directory(self):
        call, _ = self.execute([])
        self.assertIsNotNone(call)
        config, resume = call.args
        self.assertEqual(config['model']['name'], 'changeformer_v6')
        self.assertEqual(config['train']['epochs'], 100)
        self.assertEqual(config['device'], 'cuda')
        self.assertIsNotNone(config['train']['pretrained'])
        self.assertEqual(config['data']['positive_crop_probability'], .5)
        self.assertEqual(config['loss']['name'], 'ce_dice')
        self.assertIsNone(resume)

    def test_direct_file_preserves_explicit_config_resume_and_overrides(self):
        call, _ = self.execute(['--config', 'configs/smoke.json', '--run-dir',
                                'results/direct_entrypoint_test', '--max-updates', '1',
                                '--resume', 'results/direct_entrypoint_test/last.pt'])
        config, resume = call.args
        self.assertEqual(config['device'], 'cpu')
        self.assertEqual(config['train']['epochs'], 3)
        self.assertEqual(config['train']['run_dir'], 'results/direct_entrypoint_test')
        self.assertEqual(config['train']['max_updates'], 1)
        self.assertEqual(resume, 'results/direct_entrypoint_test/last.pt')

    def test_direct_file_help_does_not_start_training(self):
        call, output = self.execute(['--help'])
        self.assertIsNone(call)
        self.assertIn('--config', output)
        self.assertIn('--resume', output)

    def test_loading_file_without_main_does_not_start_training(self):
        call, _ = self.execute([], run_name='direct_file_import_check')
        self.assertIsNone(call)


if __name__ == '__main__':
    unittest.main()

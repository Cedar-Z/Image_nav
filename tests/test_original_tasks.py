"""Regression tests for the matched A/B task protocol. No renderer required."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from go2_gs_image_nav.configuration import DEFAULT_CONFIG, load_config
from go2_gs_image_nav.experiments.frame_rate import run
from go2_gs_image_nav.gsnav import collect


class OriginalTasksTest(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / 'assets/gsnav/training/train/manifest.json'
        baseline = json.loads(path.read_text())
        self.seed = baseline['seed']
        self.tasks = [entry['task'] for entry in baseline['episodes']]

    def test_original_pose_and_order(self):
        collect.validate_tasks(self.tasks, self.seed, len(self.tasks))
        changed = deepcopy(self.tasks)
        changed[0]['goal'][2] += 0.01
        for tasks, seed, count in [(changed, self.seed, 36), (self.tasks, self.seed+1, 36),
                                   (self.tasks, self.seed, 35), (self.tasks[:1]*2, self.seed, 2)]:
            with self.subTest(seed=seed, count=count), self.assertRaises(ValueError):
                collect.validate_tasks(tasks, seed, count)

    def test_no_sampling_or_mixed_resume(self):
        config = load_config()
        with (tempfile.TemporaryDirectory() as tmp, patch.object(collect, 'Scene') as scene,
              patch.object(collect, 'MPCExpert'), patch.object(collect, 'VisualGuide'),
              patch.object(collect, 'Go2Plant') as plant):
            scene.return_value.manifest = {'source_sha256': 'test-map'}
            plant.return_value.initialise.side_effect = InterruptedError()
            with self.assertRaises(InterruptedError):
                collect.collect(config, tmp, seed=self.seed, episodes=36, tasks=self.tasks)
            scene.return_value.tasks.assert_not_called()
            first = self.tasks[0]['start']
            plant.return_value.initialise.assert_called_once_with(first)
            with self.assertRaisesRegex(ValueError, 'configuration/source changed'):
                collect.collect(config, tmp, seed=self.seed, episodes=36, tasks=self.tasks[::-1])
            (Path(tmp) / 'progress.json').write_text(json.dumps([{'task': self.tasks[1]}]))
            with self.assertRaisesRegex(ValueError, 'does not match'):
                collect.collect(config, tmp, seed=self.seed, episodes=36, tasks=self.tasks)

    def test_completed_collection_must_match_original(self):
        config = load_config()
        protocol = dict(map_sha256='map', collector_sha256='code', datasets={
            'train': dict(seed=self.seed, episodes=36, tasks=self.tasks)})
        with tempfile.TemporaryDirectory() as tmp:
            directory = run.dataset_path(Path(tmp), '5hz-4frames', 'train')
            directory.mkdir(parents=True)
            run.write_json(directory / 'manifest.json', dict(
                split='train', source_sha256='map', collector_source_sha256='code',
                seed=self.seed, model_spec=config['gsnav']['model'],
                episodes=[dict(task=task) for task in self.tasks[::-1]]))
            with self.assertRaisesRegex(ValueError, 'locked A/B study'):
                run.collect_datasets(Path(tmp), {'5hz-4frames': DEFAULT_CONFIG}, protocol)

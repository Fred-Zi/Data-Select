import base64
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from evaluation.vinci import judge as visual


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def response(status, payload):
    return Mock(status_code=status, json=Mock(return_value=payload))


def rating(score, model='gpt-6-luna'):
    return response(200, {'model': model, 'choices': [
        {'message': {'content': f'Comments:\nGood chart.\n\n**Score:** {score}/100\n---'}, 'finish_reason': 'stop'}]})


class ChartJudgeTests(unittest.TestCase):
    key = 'test-key-not-for-storage'

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.inputs = self.work/'inputs'
        self.out = self.work/'result'
        self.chart = 'chart600'
        self.report = self.out/'reports/chart600.json'
        self.inputs.mkdir()
        self.secret_text = self.key.encode()
        self.rubric = patch.object(visual, 'rubric', return_value='chart rubric').start()
        self.addCleanup(patch.stopall)

    def setup_split(self, executed):
        rows = []
        for i, flag in enumerate(executed):
            sid = str(i)
            ref = self.inputs/f'{sid}.png'
            ref.write_bytes(b'reference'+bytes([i]))
            rows.append(dict(id=sid, image=ref.name))
            if flag:
                rend = self.out/'renders'/self.chart/f'{sid}.png'
                rend.parent.mkdir(parents=True, exist_ok=True)
                rend.write_bytes(b'candidate'+bytes([i]))
            save(self.out/'scores'/self.chart/f'{sid}.json', dict(
                id=sid, metrics={'execution': int(flag)},
                signature={'image_sha256': hashlib.sha256(ref.read_bytes()).hexdigest(), 'prediction_sha256': sid}))
        save(self.inputs/'chart600.json', rows)
        save(self.report, dict(split=self.chart, requested=len(rows), scored=len(rows),
                               complete=True, official_split_size=600, metric_denominator=len(rows),
                               metrics_percent={'execution_rate': 50.0, 'high_l': None}))

    def run_judge(self, **overrides):
        kwargs = dict(api_key=self.key, workers=1)
        kwargs.update(overrides)
        visual.judge(self.inputs, self.out, [self.chart], None, **kwargs)

    def test_cache_request_and_full_denominator(self):
        self.setup_split([False, True])
        with patch.object(visual.requests, 'post', return_value=rating(76)) as post:
            self.run_judge()
            self.run_judge(api_key='')
        post.assert_called_once()
        args, kwargs = post.call_args
        self.assertEqual(args[0], 'https://api.poixe.com/v1/chat/completions')
        self.assertEqual(kwargs['headers']['Authorization'], 'Bearer '+self.key)
        self.assertFalse(kwargs['allow_redirects'])
        content = kwargs['json']['messages'][0]['content']
        self.assertEqual([base64.b64decode(x['image_url']['url'].split(',',1)[1]) for x in content[1:]],
                         [b'reference\x01', b'candidate\x01'])
        summary = json.loads(self.report.read_bytes())
        self.assertTrue(summary['judge']['complete'])
        self.assertEqual(summary['metrics_percent']['high_l'], 38)
        self.assertEqual(summary['metrics_percent']['high_l_rendered_only'], 76)
        with (self.out/'metrics.csv').open() as stream:
            columns = {row['metric']: row for row in csv.DictReader(stream)}
        self.assertEqual(int(columns['high_l']['metric_denominator']), 2)
        self.assertEqual(int(columns['high_l_rendered_only']['metric_denominator']), 1)
        self.assertEqual(json.loads((self.out/'metrics.json').read_bytes()), [summary])

    def test_partial_result_is_blank_and_only_missing_request_retried(self):
        self.setup_split([True, True, False])
        rejected = response(401, {'error': 'Rejected: '+self.key})
        with patch.object(visual.requests, 'post', side_effect=[rating(90), rejected]) as post:
            with self.assertRaisesRegex(RuntimeError, 'HTTP 401') as failure:
                self.run_judge()
        self.assertNotIn(self.key, str(failure.exception))
        self.assertEqual(post.call_count, 2)
        partial = json.loads(self.report.read_bytes())
        self.assertEqual(partial['judge']['accepted'], 1)
        self.assertFalse(partial['judge']['complete'])
        self.assertIsNone(partial['metrics_percent']['high_l'])
        self.assertIsNone(partial['metrics_percent']['high_l_rendered_only'])
        with patch.object(visual.requests, 'post', return_value=rating(30)) as resume:
            self.run_judge()
        resume.assert_called_once()
        self.assertEqual(json.loads(self.report.read_bytes())['metrics_percent']['high_l'], 40)
        for f in self.out.rglob('*'):
            if f.is_file():
                self.assertNotIn(self.secret_text, f.read_bytes())

    def test_invalid_reply_or_model_cannot_fill_score(self):
        self.setup_split([True])
        malformed = rating('101')
        with patch.object(visual.requests,'post', return_value=malformed) as post, patch.object(visual.time,'sleep'):
            with self.assertRaisesRegex(RuntimeError, 'after 4 attempts'):
                self.run_judge()
        self.assertEqual(post.call_count, 4)
        with patch.object(visual.requests,'post', return_value=rating('99', model='another-model')) as post:
            with self.assertRaisesRegex(RuntimeError, 'different model'):
                self.run_judge()
        post.assert_called_once()
        report = json.loads(self.report.read_bytes())
        self.assertIsNone(report['metrics_percent']['high_l'])
        self.assertEqual(report['judge']['accepted'], 0)

    def test_changed_render_requires_new_judgment(self):
        self.setup_split([True])
        with patch.object(visual.requests, 'post', side_effect=[rating(70), rating(85)]) as post:
            self.run_judge()
            (self.out/'renders'/self.chart/'0.png').write_bytes(b'new render')
            self.run_judge()
        self.assertEqual(post.call_count, 2)
        self.assertEqual(json.loads(self.report.read_bytes())['metrics_percent']['high_l'], 85)

    def test_credential_errors_do_not_echo_key(self):
        self.setup_split([True])
        with patch.object(visual.requests,'post') as post:
            with self.assertRaises(ValueError) as failure:
                self.run_judge(api_key=self.key+'\nextra')
            self.assertNotIn(self.key, str(failure.exception))
            post.assert_not_called()

    def test_provider_token_parameter_fallback(self):
        self.setup_split([True])
        rejected = response(400, {'error': 'unknown max_completion_tokens'})
        with patch.object(visual.requests, 'post', side_effect=[rejected, rating('99.5')]) as post, patch.object(visual.time, 'sleep'):
            self.run_judge()
        self.assertEqual(post.call_count, 2)
        self.assertNotIn('max_completion_tokens', post.call_args.kwargs['json'])
        self.assertEqual(post.call_args.kwargs['json']['max_tokens'], 3000)
        self.assertEqual(json.loads(self.report.read_bytes())['metrics_percent']['high_l'], 99.5)

    def test_no_chart_renders(self):
        self.setup_split([False, False])
        with patch.object(visual.requests,'post') as post:
            self.run_judge(api_key=None)
        self.rubric.assert_not_called()
        post.assert_not_called()
        report = json.loads(self.report.read_bytes())
        self.assertEqual(report['metrics_percent']['high_l'], 0)
        self.assertIsNone(report['metrics_percent']['high_l_rendered_only'])


class RubricTests(unittest.TestCase):
    def test_pinned_original_without_network(self):
        with patch.object(visual.requests, 'get') as http:
            self.assertEqual(hashlib.sha256(visual.rubric().encode()).hexdigest(), visual.RUBRIC_SHA)
            http.assert_not_called()


if __name__ == '__main__':
    unittest.main()

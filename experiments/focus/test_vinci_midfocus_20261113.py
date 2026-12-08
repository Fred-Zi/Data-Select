"""Selection invariants and original SFT argument equivalence."""
import ast
from pathlib import Path
import unittest
from unittest.mock import patch
import tempfile
import io
from PIL import Image
import vinci_midfocus_20261113 as run

import numpy as np

from focus import layer_focus
from vinci_midfocus_20261113 import choose


class SelectionTests(unittest.TestCase):
    def test_opposite_rankings_with_identical_unsupported_branch(self):
        rows={'svg':[dict(id=i,key=f'row{i}') for i in range(10)]}
        scores={i:float(i) for i in range(8)}
        selected,summary=choose([dict(task='svg',pool=10,selected=4)],4,rows,scores)
        # Largest remainder gives supported3/unsupported1.
        self.assertEqual(summary[0]['selected_supported'],3)
        self.assertEqual(set(selected['top'])&set(scores),{5,6,7})
        self.assertEqual(set(selected['bottom'])&set(scores),{0,1,2})
        self.assertEqual(set(selected['top'])-set(scores),set(selected['bottom'])-set(scores))

    def test_ties_do_not_depend_on_source_order_and_na_stays_shared(self):
        a=[dict(id=i,key=f'row{i}') for i in range(20)]
        strata=[dict(task='web',pool=20,selected=6)]
        scores={i:1. for i in range(12)}
        left,_=choose(strata,6,{'web':a},scores)
        right,_=choose(strata,6,{'web':a[::-1]},scores)
        for arm in left:
            np.testing.assert_array_equal(left[arm],right[arm])
        np.testing.assert_array_equal(left['top'],left['bottom'])

    def test_zero_quota_and_fully_unsupported_tasks(self):
        strata=[dict(task='manim',pool=1,selected=0),dict(task='latex',pool=10,selected=2)]
        rows={'manim':[dict(id=100,key='m')],
              'latex':[dict(id=i,key=f'l{i}') for i in range(10)]}
        selected,summary=choose(strata,2,rows,{})
        np.testing.assert_array_equal(selected['top'],selected['bottom'])
        self.assertNotIn(100,selected['top'])

    def test_area_normalization_precedes_layer_mean(self):
        a=np.asarray([[1.,3.],[100.,0.],[4.,2.],[5.,5.]])
        values=layer_focus(a,np.ones(2),np.asarray([1.,0.]))
        np.testing.assert_allclose(values,[.5,2.,4/3,1.])
        self.assertNotAlmostEqual(float(values.mean()),float(layer_focus(a.mean(0),np.ones(2),np.asarray([1.,0.]))))

    def failure_fixture(self):
        data=io.BytesIO()
        Image.new('RGB',(16,16),'white').save(data,format='PNG')
        raw=dict(image=data.getvalue(),user_content='<image>\nReproduce',
                 assistant_content='<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16"><rect width="8" height="8" fill="red"/></svg>')
        return raw,'fixture','svg'

    def test_unstable_mapping_retries_then_common_na(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp)/'work').mkdir()
            with patch.object(run,'ROOT',Path(temp)), patch.object(run,'reserve'), patch.object(run,'record',return_value=self.failure_fixture()):
                with patch('render_example.render_candidate',side_effect=ValueError('Non-deterministic rendering; visibility result invalid')) as render:
                    report,target=run.render_one(1)
        self.assertEqual(render.call_count,2)
        self.assertEqual(report['state'],'unsupported')
        self.assertEqual(report['reason'],'unstable_input_mapping_after_two_attempts')
        self.assertEqual(len(report['stability_attempts']),2)
        self.assertIsNone(target)

    def test_two_render_deadlines_preserve_row_as_null_support(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp)/'work').mkdir()
            with patch.object(run,'ROOT',Path(temp)), patch.object(run,'reserve'), patch.object(run,'record',return_value=self.failure_fixture()):
                with patch('render_example.render_candidate',side_effect=run.RenderDeadline('sample budget')) as render:
                    report,target=run.render_one(1)
        self.assertEqual(render.call_count,2)
        self.assertEqual(report['id'],1)
        self.assertEqual(report['state'],'unsupported')
        self.assertEqual(report['reason'],'render_compute_budget_exhausted_after_two_attempts')
        self.assertEqual(len(report['render_budget_attempts']),2)
        self.assertNotIn('focus',report)
        self.assertIsNone(target)

    def test_first_deadline_then_real_render_error_is_not_fake_focus(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp)/'work').mkdir()
            with patch.object(run,'ROOT',Path(temp)), patch.object(run,'reserve'), patch.object(run,'record',return_value=self.failure_fixture()):
                with patch('render_example.render_candidate',side_effect=[run.RenderDeadline('sample budget'),ValueError('invalid SVG source')]) as render:
                    report,target=run.render_one(1)
        self.assertEqual(render.call_count,2)
        self.assertIn('invalid SVG source',report['reason'])
        self.assertEqual(len(report['render_budget_attempts']),1)
        self.assertIsNone(target)

    def test_memory_failure_remains_fatal_not_a_bottom_score(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp)/'work').mkdir()
            with patch.object(run,'ROOT',Path(temp)), patch.object(run,'reserve'), patch.object(run,'record',return_value=self.failure_fixture()):
                with patch('render_example.render_candidate',side_effect=MemoryError('fixture memory failure')) as render:
                    with self.assertRaises(MemoryError):run.render_one(1)
        self.assertEqual(render.call_count,2)

    def test_training_arguments_identical_to_completed_random_run(self):
        def argv(path):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='argv' for t in node.targets):
                    return ast.dump(node.value)
            raise AssertionError('No training argv')
        root=Path(__file__).parent
        self.assertEqual(argv(root/'train_subset.py'),argv(root/'train_midfocus_20261113.py'))


if __name__=='__main__':
    unittest.main()

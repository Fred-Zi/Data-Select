"""Meaningful CPU contracts for the area-controlled causal experiment."""
import ast
import unittest
import numpy as np

from vfl_size_common import ATTRS,FAMILIES,SIZES,ROOT,read,split_of
from vfl_size_data import source
from vfl_size_cpu import grouped_test,holm


class VFLSizeContracts(unittest.TestCase):
    def test_only_target_source_changes(self):
        for task,families in FAMILIES.items():
            for family in families:
                for attr in ATTRS:
                    a,sa=source(task,family,attr,'a',1.5);b,sb=source(task,family,attr,'b',1.5)
                    self.assertEqual(a[:sa[0]],b[:sb[0]])
                    self.assertEqual(a[sa[1]:],b[sb[1]:])
                    self.assertNotEqual(a[sa[0]:sa[1]],b[sb[0]:sb[1]])
                    if task=='chart':ast.parse(a);ast.parse(b)

    def test_family_split_keeps_all_interventions_together(self):
        for task,families in FAMILIES.items():
            dev={f for f in families if split_of(task,f)=='dev'}
            test=set(families)-dev
            self.assertEqual(len(dev),8);self.assertEqual(len(test),8)
            self.assertFalse(dev&test)

    def test_real_area_preflight_all24_cells(self):
        audit=read(ROOT/'area_preflight.json');self.assertEqual(audit['state'],'passed')
        rows=audit['rows'];self.assertEqual(len(rows),24)
        self.assertEqual(len({(r['task'],r['attribute'],r['size']) for r in rows}),24)
        for r in rows:self.assertLessEqual(abs(r['change_fraction']/SIZES[r['size']]-1),.04)

    def test_paired_cluster_test_has_no_direction_pseudoreplication(self):
        null=grouped_test([0.]*8);signal=grouped_test([1.]*8)
        self.assertEqual(null['p'],1.);self.assertEqual(signal['p'],1/256)
        self.assertEqual(signal['ci95'],[1.,1.]);self.assertEqual(signal['n_clusters'],8)

    def test_holm_controls_whole_family(self):
        rows=[dict(p=.01),dict(p=.04),dict(p=.2)]
        holm(rows);np.testing.assert_allclose([r['holm_p'] for r in rows],[.03,.08,.2])


if __name__=='__main__':unittest.main()

"""Persist actual repair regression results, without promoting experiment gates."""
import sys
import unittest
from runtime import atomic_json


def main():
    modules=['test_render_regressions','test_parquet_pages','test_adapter','test_focus']
    suite=unittest.defaultTestLoader.loadTestsFromNames(modules)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    atomic_json('/storage/zjs/res/selection_v2/reports/repair_regressions.json',dict(
        state='passed' if result.wasSuccessful() else 'failed',tests_run=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),modules=modules))
    if not result.wasSuccessful():sys.exit(1)


if __name__=='__main__':main()

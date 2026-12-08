"""Persist the isolated monitor-recovery test result."""
import unittest
from runtime import atomic_json


def main():
    suite=unittest.defaultTestLoader.loadTestsFromName('test_monitor')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    atomic_json('/storage/zjs/res/selection_v2/reports/monitor_validation.json',dict(
        state='passed' if result.wasSuccessful() else 'failed',tests_run=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),real_gpu_or_training_jobs_launched_by_tests=False))
    if not result.wasSuccessful():raise SystemExit(1)


if __name__=='__main__':main()

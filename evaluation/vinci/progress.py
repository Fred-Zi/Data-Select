"""Progress reporting and compatibility with pre-progress Vinci predictions."""

# Only this reporting-only scheduler revision is equivalent to the published
# 2105dec scheduler. Future scheduler changes get their actual source hash.
SCHEDULER_ALIASES = {
    'ba5b9a66700e03c5a1ecfe68d8935cd9cac7c07e41a439f59cd9054b72917c05':
        '13f2f5b91b9d6553feb326ad8b57761fee10f11248b63782483eeb5e04fc9bc2',
}


def update_progress(bar, cached, written):
    # Each spawned worker owns one counter and advances it after os.replace.
    delta = cached + sum(written) - bar.n
    if delta > 0:
        bar.update(delta)

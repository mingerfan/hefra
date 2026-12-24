"""Named Phase 3A regression entry point. Keep all cases in their original suites."""


def load_tests(loader, standard_tests, pattern):
    # Normal discovery already visits the original modules.
    if pattern is None:
        standard_tests.addTests(loader.loadTestsFromNames([
            "arranger.tests.test_r33_p02_fast_pipeline",
            "tests.test_p3_bootstrap_and_resident_wiring",
        ]))
    return standard_tests

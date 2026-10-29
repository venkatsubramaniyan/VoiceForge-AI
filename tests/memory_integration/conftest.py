def pytest_addoption(parser):
    parser.addoption("--run-memory-live", action="store_true", default=False)

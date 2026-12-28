import asyncio

import pytest

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def pytest_addoption(parser):
    parser.addoption("--run-live", action="store_true", help="run real Groq / Gemini tests")
    parser.addoption("--delay", type=float, default=3.0, help="seconds between live calls")


def pytest_configure(config):
    config.addinivalue_line("markers", "live: hits real provider APIs")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-live"):
        return
    skip = pytest.mark.skip(reason="needs --run-live")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def run():
    """One event loop for the whole session, so shared async clients stay usable."""
    loop = asyncio.new_event_loop()
    yield loop.run_until_complete
    loop.close()
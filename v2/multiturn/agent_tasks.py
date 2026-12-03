"""Agent-loop tasks over small fake repositories: 16 fixes, 10 look-ups and 6 writes.

- fix:    make the fake test suite pass; checks are regexes over the edited files, written to
          accept the reasonable fixes, and each carries the failure message run_tests prints.
- lookup: answer a question that needs facts from two or more files; the final reply must match
          every ``answer`` pattern.
- write:  create or extend a file from facts found elsewhere in the repository.

``min_steps`` is a hand count of the tool calls a careful agent needs (look, read, act, verify).
"""

from __future__ import annotations

from agent_env import AgentTask, Check

FIX_REQUEST = "The test suite is failing. Find the bug, fix it, and make sure run_tests passes."
README = "# {name}\n\nRun the tests with `run_tests`.\n"


def _repo(name: str, files: dict[str, str], checks: list[Check] = ()) -> dict[str, str]:
    return {"README.md": README.format(name=name), **_test_stubs(checks), **files}


def _test_stubs(checks: list[Check]) -> dict[str, str]:
    """A test file for every check whose file the task does not write out by hand, so an agent
    that looks for the failing test finds it. A task that asks for a test file gets none."""
    stubs: dict[str, str] = {}
    for check in checks:
        path, _, name = check.name.partition("::")
        if path == check.path or not name:
            continue
        body = f"def {name}():\n    # {check.failure}\n    ...\n"
        stubs[path] = stubs.get(path, "") + body
    return stubs


def _fix(task_id: str, files: dict[str, str], checks: list[Check], steps: int = 4,
         request: str = FIX_REQUEST) -> AgentTask:  # fmt: skip
    repo = _repo(task_id, files, checks)
    return AgentTask(task_id, "fix", request, repo, tuple(checks), (), steps)


def _lookup(task_id: str, request: str, files: dict[str, str], answer: list[str],
            steps: int = 3) -> AgentTask:  # fmt: skip
    return AgentTask(task_id, "lookup", request, _repo(task_id, files), (), tuple(answer), steps)


def _write(task_id: str, request: str, files: dict[str, str], checks: list[Check],
           steps: int = 4) -> AgentTask:  # fmt: skip
    repo = _repo(task_id, files, checks)
    return AgentTask(task_id, "write", request, repo, tuple(checks), (), steps)


C = Check
FIX_TASKS = [
    _fix("greet-typo", {
        "src/greet.py": 'def greet(name):\n    return "Helo, " + name + "!"\n',
        "tests/test_greet.py": 'from src.greet import greet\n\ndef test_greet():\n    assert greet("Ann") == "Hello, Ann!"\n',
    }, [C("tests/test_greet.py::test_greet", "src/greet.py", (r"Hello, ",),
          "assert greet('Ann') == 'Hello, Ann!'", (r"Helo",))]),
    _fix("timeout-config", {
        "src/config.py": "DEFAULT_TIMEOUT = 30  # seconds\nRETRIES = 2\n",
        "docs/config.md": "# Configuration\n\nThe default timeout is 60 seconds (raised from 30 in v2).\n",
        "tests/test_config.py": "from src.config import DEFAULT_TIMEOUT\n\ndef test_timeout():\n    assert DEFAULT_TIMEOUT == 60\n",
    }, [C("tests/test_config.py::test_timeout", "src/config.py", (r"DEFAULT_TIMEOUT\s*=\s*60\b",),
          "assert DEFAULT_TIMEOUT == 60")]),
    _fix("sum-off-by-one", {
        "src/mathx.py": "def sum_to(n):\n    total = 0\n    for i in range(1, n):\n        total += i\n    return total\n",
        "tests/test_mathx.py": "from src.mathx import sum_to\n\ndef test_sum_to():\n    assert sum_to(4) == 10\n",
    }, [C("tests/test_mathx.py::test_sum_to", "src/mathx.py",
          (r"range\(\s*1\s*,\s*n\s*\+\s*1\s*\)|range\(\s*n\s*\+\s*1\s*\)|n\s*\*\s*\(\s*n\s*\+\s*1\s*\)",),
          "assert sum_to(4) == 10 (got 6)", (r"range\(\s*1\s*,\s*n\s*\)",))]),
    _fix("adult-boundary", {
        "src/rules.py": "ADULT_AGE = 18\n\ndef is_adult(age):\n    return age > ADULT_AGE\n",
        "tests/test_rules.py": "from src.rules import is_adult\n\ndef test_eighteen_is_adult():\n    assert is_adult(18)\n",
    }, [C("tests/test_rules.py::test_eighteen_is_adult", "src/rules.py",
          (r"age\s*>=\s*ADULT_AGE|ADULT_AGE\s*<=\s*age|age\s*>=\s*18|age\s*>\s*ADULT_AGE\s*-\s*1",),
          "assert is_adult(18) (got False)")]),
    _fix("email-key", {
        "src/models.py": 'def make_user(name, email):\n    return {"name": name, "email": email}\n',
        "src/notify.py": 'def recipient(user):\n    return user["mail"]\n',
        "tests/test_notify.py": 'from src.models import make_user\nfrom src.notify import recipient\n\ndef test_recipient():\n    assert recipient(make_user("a", "a@x.io")) == "a@x.io"\n',
    }, [C("tests/test_notify.py::test_recipient", "src/notify.py", (r"""["']email["']""",),
          "KeyError: 'mail'", (r"""["']mail["']""",))], steps=5),
    _fix("discount", {
        "src/pricing.py": "def apply_discount(price, discount):\n    \"\"\"discount is a fraction, 0.2 means 20% off\"\"\"\n    return price * discount\n",
        "tests/test_pricing.py": "from src.pricing import apply_discount\n\ndef test_twenty_percent():\n    assert apply_discount(100, 0.2) == 80\n",
    }, [C("tests/test_pricing.py::test_twenty_percent", "src/pricing.py",
          (r"1\s*-\s*discount|price\s*-\s*price\s*\*\s*discount|price\s*-\s*\(?\s*price\s*\*\s*discount",),
          "assert apply_discount(100, 0.2) == 80 (got 20.0)", (r"(?m)return\s+price\s*\*\s*discount\s*$",))]),
    _fix("version-sync", {
        "pyproject.toml": '[project]\nname = "ledgerly"\nversion = "1.3.0"\n',
        "ledgerly/__init__.py": '__version__ = "1.2.9"\n',
        "tests/test_version.py": "def test_version_matches_pyproject():\n    assert ledgerly.__version__ == pyproject_version()\n",
    }, [C("tests/test_version.py::test_version_matches_pyproject", "ledgerly/__init__.py",
          (r"""__version__\s*=\s*["']1\.3\.0["']""",), "assert '1.2.9' == '1.3.0'")], steps=5),
    _fix("port-mismatch", {
        "docker-compose.yml": "services:\n  web:\n    ports:\n      - \"8080:8080\"\n",
        "app/settings.py": "HOST = \"0.0.0.0\"\nPORT = 8000\n",
        "tests/test_settings.py": "def test_port_matches_compose():\n    assert settings.PORT == compose_port()\n",
    }, [C("tests/test_settings.py::test_port_matches_compose", "app/settings.py",
          (r"PORT\s*=\s*8080\b",), "assert 8000 == 8080")], steps=5),
    _fix("slugify-two-bugs", {
        "utils/strings.py": "def slugify(title):\n    return title.strip().replace(\" \", \"_\")\n",
        "tests/test_strings.py": "from utils.strings import slugify\n\ndef test_dashes():\n    assert slugify('a b') == 'a-b'\n\ndef test_lowercase():\n    assert slugify('Hello World') == 'hello-world'\n",
    }, [C("tests/test_strings.py::test_dashes", "utils/strings.py",
          (r"""replace\(\s*["'] ["']\s*,\s*["']-["']\s*\)|["']-["']\.join""",),
          "assert slugify('a b') == 'a-b' (got 'a_b')"),
        C("tests/test_strings.py::test_lowercase", "utils/strings.py", (r"\.lower\(\)",),
          "assert slugify('Hello World') == 'hello-world' (got 'Hello_World')")], steps=5),
    _fix("import-typo", {
        "src/helpers.py": "def format_date(value):\n    return value.strftime('%Y-%m-%d')\n",
        "src/app.py": "from src.helpers import fromat_date\n\ndef stamp(value):\n    return fromat_date(value)\n",
        "tests/test_app.py": "from src.app import stamp\n\ndef test_stamp():\n    assert stamp(date(2026, 1, 2)) == '2026-01-02'\n",
    }, [C("tests/test_app.py::test_stamp", "src/app.py", (r"format_date",),
          "ImportError: cannot import name 'fromat_date' from 'src.helpers'", (r"fromat_date",))]),
    _fix("log-level", {
        "config/logging.yaml": "root:\n  level: DEBUG\n  handlers: [console]\n",
        "docs/ops.md": "# Operations\n\nProduction logs at INFO. DEBUG is for local runs only.\n",
        "tests/test_logging.py": "def test_production_level():\n    assert load('config/logging.yaml')['root']['level'] == 'INFO'\n",
    }, [C("tests/test_logging.py::test_production_level", "config/logging.yaml",
          (r"level:\s*INFO",), "assert 'DEBUG' == 'INFO'")]),
    _fix("retries", {
        "src/client.py": "MAX_RETRIES = 0\nBACKOFF_SECONDS = 2\n",
        "docs/client.md": "The client retries failed requests 3 times with a 2 second backoff.\n",
        "tests/test_client.py": "def test_retries_documented():\n    assert client.MAX_RETRIES == 3\n",
    }, [C("tests/test_client.py::test_retries_documented", "src/client.py",
          (r"MAX_RETRIES\s*=\s*3\b",), "assert 0 == 3")]),
    _fix("timeout-units", {
        "src/http.py": "# all timeouts in this module are in milliseconds\nTIMEOUT_MS = 5\n",
        "tests/test_http.py": "def test_five_second_timeout():\n    assert http.TIMEOUT_MS == 5000\n",
    }, [C("tests/test_http.py::test_five_second_timeout", "src/http.py",
          (r"TIMEOUT_MS\s*=\s*5_?000\b|TIMEOUT_MS\s*=\s*5\s*\*\s*1_?000",), "assert 5 == 5000")]),
    _fix("rounding", {
        "src/invoice.py": "def total(lines):\n    total = sum(line['amount'] for line in lines)\n    return round(total, 1)\n",
        "tests/test_invoice.py": "def test_cents():\n    assert total([{'amount': 10.25}]) == 10.25\n",
    }, [C("tests/test_invoice.py::test_cents", "src/invoice.py", (r"round\(\s*total\s*,\s*2\s*\)",),
          "assert 10.2 == 10.25")]),
    _fix("staging-flag", {
        "config/staging.json": '{\n  "new_checkout": false,\n  "debug": true\n}\n',
        "config/production.json": '{\n  "new_checkout": false,\n  "debug": false\n}\n',
        "docs/flags.md": "new_checkout is on in staging and stays off in production until launch.\n",
        "tests/test_flags.py": "def test_flags():\n    assert staging['new_checkout'] and not production['new_checkout']\n",
    }, [C("tests/test_flags.py::test_staging_on", "config/staging.json",
          (r'"new_checkout":\s*true',), "assert staging['new_checkout'] is True"),
        C("tests/test_flags.py::test_production_off", "config/production.json",
          (r'"new_checkout":\s*false',), "assert production['new_checkout'] is False")], steps=5),
    _fix("three-bugs", {
        "src/greet.py": 'def greet(name):\n    return "Helo, " + name + "!"\n',
        "app/settings.py": "PORT = 8000\n",
        "docker-compose.yml": "services:\n  web:\n    ports:\n      - \"8080:8080\"\n",
        "src/client.py": "MAX_RETRIES = 0\n",
        "docs/client.md": "The client retries failed requests 3 times.\n",
    }, [C("tests/test_greet.py::test_greet", "src/greet.py", (r"Hello, ",),
          "assert greet('Ann') == 'Hello, Ann!'", (r"Helo",)),
        C("tests/test_settings.py::test_port_matches_compose", "app/settings.py",
          (r"PORT\s*=\s*8080\b",), "assert 8000 == 8080"),
        C("tests/test_client.py::test_retries_documented", "src/client.py",
          (r"MAX_RETRIES\s*=\s*3\b",), "assert 0 == 3")], steps=9,
        request="Three tests are failing. Fix all of them and make sure run_tests passes."),
]

LOOKUP_TASKS = [
    _lookup("payments-owner-port", "Which team owns the payments service, and which port does it listen on in production? Look it up in the repo.", {
        "services/payments/README.md": "# Payments\n\nOwned by the Ledger team (#ledger on Slack).\n",
        "services/payments/config/production.yaml": "listen:\n  host: 0.0.0.0\n  port: 9402\n",
        "services/payments/config/local.yaml": "listen:\n  host: 127.0.0.1\n  port: 8002\n",
    }, [r"Ledger", r"9402"], steps=4),
    _lookup("python-versions", "Which Python version does our Docker image use, and what is the minimum version the package supports?", {
        "Dockerfile": "FROM python:3.12-slim\nWORKDIR /app\nCOPY . .\n",
        "pyproject.toml": '[project]\nname = "atlas"\nrequires-python = ">=3.11"\n',
    }, [r"3\.12", r"3\.11"]),
    _lookup("oncall", "Who is on call the week of December 8, and what is their backup?", {
        "docs/oncall.md": "# On-call\n\nThe rotation is in docs/rotation.csv. Backups are the next person in the list.\n",
        "docs/rotation.csv": "week,engineer\n2026-12-01,Lars\n2026-12-08,Farah\n2026-12-15,Mei\n",
    }, [r"Farah", r"Mei"], steps=4),
    _lookup("refund-route", "How many HTTP routes does the API define, and which handler function serves refunds?", {
        "api/routes.py": "ROUTES = [\n    ('GET', '/v1/orders', list_orders),\n    ('POST', '/v1/orders', create_order),\n    ('GET', '/v1/orders/<id>', get_order),\n    ('POST', '/v1/refunds', issue_refund),\n]\n",
        "api/handlers.py": "def list_orders(): ...\ndef create_order(): ...\ndef get_order(id): ...\ndef issue_refund(): ...\n",
    }, [r"\b(4|four)\b", r"issue_refund"]),
    _lookup("requests-pin", "Which version of requests are we pinned to, and which module imports it?", {
        "requirements.txt": "flask==3.0.2\nrequests==2.31.0\n",
        "src/fetch.py": "import requests\n\ndef get(url):\n    return requests.get(url, timeout=5)\n",
        "src/render.py": "import jinja2\n",
    }, [r"2\.31\.0", r"fetch"], steps=4),
    _lookup("api-key-env", "Which environment variable holds the payments API key, and in which file is it read?", {
        "src/settings.py": 'import os\n\nPAYMENTS_KEY = os.environ["PAYMENTS_API_KEY"]\n',
        ".env.example": "PAYMENTS_API_KEY=\nDATABASE_URL=\n",
    }, [r"PAYMENTS_API_KEY", r"settings\.py"]),
    _lookup("rate-limits", "What are our request rate limit and burst limit, and what do they add up to?", {
        "config/limits.py": "# Request limits, per minute\nRATE_LIMIT = 100\nBURST_LIMIT = 20\n",
        "config/__init__.py": "",
    }, [r"\b100\b", r"\b20\b", r"\b120\b"]),
    _lookup("dark-mode", "In which release was dark mode added, and on what date was that released?", {
        "CHANGELOG.md": "# Changelog\n\n## 2.4.0\n- Added dark mode.\n\n## 2.3.1\n- Fixed login loop.\n",
        "docs/releases.md": "| version | date |\n|---|---|\n| 2.4.0 | 2026-03-14 |\n| 2.3.1 | 2026-02-02 |\n",
    }, [r"2\.4\.0", r"2026-03-14|March 14"], steps=4),
    _lookup("billing-lead", "Who leads the team that owns the billing code, and what is their email?", {
        "CODEOWNERS": "/billing/ @billing-team\n/web/ @frontend\n",
        "docs/teams.md": "# Teams\n\n- billing-team: lead Omar Haddad, omar@ledgerly.io\n- frontend: lead Ines Duarte, ines@ledgerly.io\n",
        "billing/invoice.py": "def invoice(): ...\n",
    }, [r"Omar", r"omar@ledgerly\.io"], steps=4),
    _lookup("search-timeout", "What timeout, in seconds, does the web app use when it calls the search service?", {
        "web/search_client.py": "from config.timeouts import SEARCH_TIMEOUT\n\ndef query(q):\n    return http.get(SEARCH_URL, timeout=SEARCH_TIMEOUT)\n",
        "config/timeouts.py": "DEFAULT_TIMEOUT = 10\nSEARCH_TIMEOUT = 2.5\n",
    }, [r"2\.5"], steps=4),
]

WRITE_TASKS = [
    _write("changelog-entry", "Add an entry to CHANGELOG.md for the current version in pyproject.toml, describing the fix in issues/42.md.", {
        "pyproject.toml": '[project]\nname = "ledgerly"\nversion = "1.3.0"\n',
        "CHANGELOG.md": "# Changelog\n\n## 1.2.9\n- Faster CSV export.\n",
        "issues/42.md": "# 42: invoices show the wrong date\n\nFixed by converting timestamps to the customer's timezone.\n",
    }, [C("tests/test_changelog.py::test_entry", "CHANGELOG.md", (r"1\.3\.0", r"(?i)timezone|time zone"),
          "CHANGELOG.md has no 1.3.0 entry that mentions the timezone fix"),
        C("tests/test_changelog.py::test_history_kept", "CHANGELOG.md", (r"1\.2\.9",),
          "the 1.2.9 entry is gone")], steps=5),
    _write("staging-config", "Create config/staging.json: copy config/production.json, but turn debug on and use the staging database host from docs/environments.md.", {
        "config/production.json": '{\n  "debug": false,\n  "db_host": "prod-db.internal",\n  "workers": 8\n}\n',
        "docs/environments.md": "# Environments\n\n- production: prod-db.internal\n- staging: staging-db.internal\n",
    }, [C("tests/test_staging.py::test_staging", "config/staging.json",
          (r'"debug":\s*true', r"staging-db\.internal", r'"workers":\s*8'),
          "config/staging.json is missing or does not match production with debug and db_host changed")]),
    _write("slugify-test", "Add a test file tests/test_slugify.py with at least two tests for slugify in utils/strings.py, then run the tests.", {
        "utils/strings.py": "def slugify(title):\n    return title.strip().lower().replace(' ', '-')\n",
    }, [C("tests/test_slugify.py::collected", "tests/test_slugify.py",
          (r"def test_\w+[\s\S]*def test_\w+", r"slugify\("), "tests/test_slugify.py has fewer than two tests")]),
    _write("incident-summary", "Read the incident reports in incidents/ and write incidents/SUMMARY.md listing each incident's date and root cause.", {
        "incidents/2026-09-02.md": "# Outage 2026-09-02\n\nRoot cause: an expired TLS certificate on the load balancer.\n",
        "incidents/2026-10-11.md": "# Outage 2026-10-11\n\nRoot cause: a migration locked the orders table.\n",
        "incidents/2026-11-20.md": "# Outage 2026-11-20\n\nRoot cause: the disk on the queue host filled up.\n",
    }, [C("tests/test_summary.py::test_summary", "incidents/SUMMARY.md",
          (r"2026-09-02", r"2026-10-11", r"2026-11-20", r"(?i)certificate", r"(?i)migration|lock", r"(?i)disk"),
          "SUMMARY.md is missing an incident's date or root cause")], steps=6),
    _write("export-helper", "Export format_date from the helpers package by adding it to __all__ in helpers/__init__.py.", {
        "helpers/__init__.py": 'from helpers.dates import format_date\nfrom helpers.text import shout\n\n__all__ = ["shout"]\n',
        "helpers/dates.py": "def format_date(value):\n    return value.isoformat()\n",
        "helpers/text.py": "def shout(text):\n    return text.upper()\n",
    }, [C("tests/test_helpers.py::test_exports", "helpers/__init__.py",
          (r"__all__\s*=\s*\[[^\]]*format_date", r"__all__\s*=\s*\[[^\]]*shout"),
          "assert 'format_date' in helpers.__all__")], steps=3),
    _write("rename-function", "Rename the function get_usr to get_user everywhere in the repo, then run the tests.", {
        "app/models.py": "def get_usr(user_id):\n    return USERS[user_id]\n",
        "app/views.py": "from app.models import get_usr\n\ndef profile(user_id):\n    return render(get_usr(user_id))\n",
        "tests/test_models.py": "from app.models import get_user\n\ndef test_get_user():\n    assert get_user(1)\n",
    }, [C("tests/test_models.py::test_get_user", "app/models.py", (r"def get_user\(",),
          "ImportError: cannot import name 'get_user' from 'app.models'", (r"get_usr",)),
        C("tests/test_views.py::test_profile", "app/views.py", (r"get_user",),
          "ImportError: cannot import name 'get_usr' from 'app.models'", (r"get_usr",))], steps=7),
]

AGENT_TASKS = [*FIX_TASKS, *LOOKUP_TASKS, *WRITE_TASKS]
SMOKE_TASKS = ["greet-typo", "slugify-two-bugs", "payments-owner-port", "changelog-entry"]


def task_by_id(task_id: str) -> AgentTask:
    return next(task for task in AGENT_TASKS if task.task_id == task_id)

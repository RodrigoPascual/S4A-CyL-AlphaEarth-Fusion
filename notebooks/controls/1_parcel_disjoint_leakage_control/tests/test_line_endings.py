"""Everything that runs on the GPU server must have Unix line endings.

`Path.write_text` on Windows translates \n to \r\n, so any edit made through a
Python helper can silently convert a file to CRLF. On a Python module that is
harmless; on a shell script it is fatal, and the failure is close to
unreadable: bash parses `set -euo pipefail\r`, reports "pipefail: invalid
option name", and the carriage return then overwrites the beginning of its own
error message on the terminal.

That is exactly how Gate C died on 23 September, in the same second it started,
after a 52-minute Gate B. The cost of the bug was not the fix but the diagnosis,
so it gets a test.
"""

from __future__ import annotations

from pathlib import Path

import pytest


EXPERIMENT_DIR = Path(__file__).resolve().parent.parent

SHELL_SCRIPTS = sorted(EXPERIMENT_DIR.glob("*.sh"))
PYTHON_FILES = sorted(
    [*EXPERIMENT_DIR.glob("*.py"), *EXPERIMENT_DIR.glob("tests/*.py")]
)


@pytest.mark.parametrize("path", SHELL_SCRIPTS, ids=lambda p: p.name)
def test_shell_scripts_use_unix_line_endings(path):
    raw = path.read_bytes()
    assert b"\r\n" not in raw, (
        f"{path.name} has CRLF endings; bash on the GPU server will fail on the first "
        "`set -euo pipefail` with an unreadable error"
    )


@pytest.mark.parametrize("path", PYTHON_FILES, ids=lambda p: p.name)
def test_python_files_use_unix_line_endings(path):
    # Python tolerates CRLF, but a mixed tree is how the shell scripts got
    # converted in the first place: one helper rewrote whatever it touched.
    raw = path.read_bytes()
    assert b"\r\n" not in raw, f"{path.name} has CRLF endings"


def test_every_shell_script_declares_a_shebang_and_strict_mode():
    for path in SHELL_SCRIPTS:
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines[0].startswith("#!"), f"{path.name} has no shebang"
        # Anywhere before the first command: some scripts carry a long header
        # comment explaining what they cost before they set options.
        assert any(line.startswith("set -") for line in lines), (
            f"{path.name} never sets shell options, so a failing step would be "
            "carried forward instead of stopping the run"
        )

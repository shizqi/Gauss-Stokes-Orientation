import json
import subprocess
import sys
import pytest
from gauss_stokes import SolverConfig
from gauss_stokes.cli import parser, resolve_config


def test_selected_profiles():
    default = SolverConfig.from_profile()
    assert (default.c, default.k, default.max_iters, default.atol, default.btol) == (.03, 4, 100, 1e-4, 1e-4)
    assert default.preconditioner == "jacobi" and default.residual_corrections == 8
    assert default.max_pairs == 64_000_000
    assert SolverConfig.from_profile("strict").max_iters == 4000
    assert SolverConfig.from_profile("noise025").beta == 30
    assert SolverConfig.from_profile("noise05").k == 16


@pytest.mark.parametrize("settings", [
    {"c": 0}, {"c": float("nan")}, {"c": "0.03"}, {"k": 0}, {"k": 17},
    {"k": True}, {"k": 4.5}, {"beta": -1}, {"theta": 1}, {"theta": float("inf")},
    {"atol": -1}, {"max_iters": 0}, {"max_depth": 21}, {"max_pairs": 2**31},
    {"preconditioner": "typo"}, {"dtype": "float16"}, {"backend": "typo"}, {"btol": True},
])
def test_reject_bad_settings(settings):
    with pytest.raises(ValueError):
        SolverConfig(**settings)


def test_unknown_key():
    with pytest.raises(ValueError, match="Unknown configuration"):
        SolverConfig.from_profile("fast", max_iter=5)


def test_cli_precedence(tmp_path):
    config = tmp_path / "settings.json"
    config.write_text(json.dumps({"beta": 12, "k": 8}))
    args = parser().parse_args(["--profile", "noise05", "--config", str(config), "--beta", "40"])
    resolved = resolve_config(args)
    assert resolved.beta == 40 and resolved.k == 8 and resolved.c == .03


def test_import_help_and_config_without_cuda():
    code = ("import sys, gauss_stokes; from gauss_stokes import orient; "
            "from gauss_stokes.io import load_points; assert 'cupy' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)
    help_run = subprocess.run([sys.executable, "-m", "gauss_stokes", "--help"], capture_output=True, text=True)
    assert help_run.returncode == 0 and "--profile" in help_run.stdout
    config_run = subprocess.run([sys.executable, "-m", "gauss_stokes", "--print-config"], capture_output=True, text=True)
    assert config_run.returncode == 0 and json.loads(config_run.stdout)["max_iters"] == 100

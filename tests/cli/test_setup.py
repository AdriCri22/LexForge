"""Tests for the setup command."""

from __future__ import annotations

import subprocess
import sys
from unittest.mock import MagicMock

from cli.commands.setup import SetupCommand


class TestSetupCommand:
    """Tests for the SetupCommand class."""

    def test_venv_paths(self, tmp_path):
        """Test that venv paths are constructed correctly."""
        # ARRANGE
        (tmp_path / "pyproject.toml").write_text("[project]\nname = 'test'\n")
        cmd = SetupCommand(project_root=tmp_path)

        # ACT
        venv_dir, python_path, pip_path = cmd._venv_dir, cmd._python, cmd._pip

        # ASSERT
        assert venv_dir == tmp_path / ".venv"
        if sys.platform == "win32":
            assert python_path == tmp_path / ".venv" / "Scripts" / "python.exe"
            assert pip_path == tmp_path / ".venv" / "Scripts" / "pip.exe"
        else:
            assert python_path == tmp_path / ".venv" / "bin" / "python"
            assert pip_path == tmp_path / ".venv" / "bin" / "pip"

    def test_run_command_success(self, tmp_path, monkeypatch):
        """Test running a successful command."""
        # ARRANGE
        (tmp_path / "pyproject.toml").write_text("[project]\nname = 'test'\n")
        cmd = SetupCommand(project_root=tmp_path)
        mock_run = MagicMock(return_value=MagicMock(returncode=0, stdout="OK", stderr=""))
        monkeypatch.setattr("subprocess.run", mock_run)

        # ACT
        result = cmd._run_command(["echo", "test"])

        # ASSERT
        assert result is True

    def test_run_command_failure(self, tmp_path, monkeypatch):
        """Test running a failed command."""
        # ARRANGE
        (tmp_path / "pyproject.toml").write_text("[project]\nname = 'test'\n")
        cmd = SetupCommand(project_root=tmp_path)
        mock_run = MagicMock(
            side_effect=subprocess.CalledProcessError(1, "cmd", stderr="Error")
        )
        monkeypatch.setattr("subprocess.run", mock_run)

        # ACT
        result = cmd._run_command(["false"])

        # ASSERT
        assert result is False


class TestSetupCommandIntegration:
    """Integration tests for the setup command."""

    def test_setup_command_creation(self):
        """Test that setup command can be created."""
        # ARRANGE

        # ACT
        cmd = SetupCommand()

        # ASSERT
        assert cmd is not None
        assert hasattr(cmd, "run")
        assert hasattr(cmd, "_create_venv")
        assert hasattr(cmd, "_install_requirements")
        assert hasattr(cmd, "_verify_installation")

    def test_project_root_detection(self):
        """Test that project root is detected correctly."""
        # ARRANGE

        # ACT
        cmd = SetupCommand()

        # ASSERT
        assert cmd._project_root.name == "LexForge"
        assert (cmd._project_root / "pyproject.toml").exists()

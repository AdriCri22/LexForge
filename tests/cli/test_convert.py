"""Tests for the convert command."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from cli.commands.convert import ConversionCommand
from lexforge.internal.application.report import ConversionReport


def _mock_result(ok: bool = True, error: str = "") -> MagicMock:
    result = MagicMock()
    result.ok = ok
    result.error = error
    result.markdown = "# Test\n\nContent"
    result.report = ConversionReport()
    result.report.output = ""
    return result


def _configure_run(monkeypatch, *, pdfs=None, result=None, roots=None):
    mock_iter = MagicMock()
    mock_iter.return_value = pdfs if pdfs is not None else [Path("doc.pdf")]
    mock_select = MagicMock()
    mock_select.return_value = ["test_dir"]
    mock_roots = MagicMock()
    mock_roots.return_value = roots if roots is not None else [Path("test_dir")]
    mock_names_instance = MagicMock()
    mock_names_instance.reserve.side_effect = lambda x: x
    mock_names = MagicMock()
    mock_names.return_value = mock_names_instance
    mock_convert = MagicMock()
    mock_convert.return_value = result if result is not None else _mock_result()
    monkeypatch.setattr("cli.commands.convert.iter_pdfs", mock_iter)
    monkeypatch.setattr("cli.commands.convert.select_inputs", mock_select)
    monkeypatch.setattr("cli.commands.convert.directory_roots", mock_roots)
    monkeypatch.setattr("cli.commands.convert.OutputNames", mock_names)
    monkeypatch.setattr("cli.commands.convert.convert_pdf", mock_convert)
    return mock_convert


class TestConvertCommand:
    """Tests for the convert command."""

    def test_run_success_with_pdfs(self, tmp_path, monkeypatch):
        """Test successful conversion of PDFs."""
        # ARRANGE
        pdf1 = tmp_path / "doc1.pdf"
        pdf1.touch()
        pdf2 = tmp_path / "doc2.pdf"
        pdf2.touch()
        (tmp_path / "doc1.md").write_text("# Doc 1\n\nContent here.")
        (tmp_path / "doc2.md").write_text("# Doc 2\n\nContent here.")
        _configure_run(
            monkeypatch,
            pdfs=[Path("doc1.pdf"), Path("doc2.pdf")],
            result=_mock_result(),
        )
        cmd = ConversionCommand()

        # ACT
        result = cmd.run(["test_dir"])

        # ASSERT
        assert result == 0

    def test_run_no_pdfs_found(self, monkeypatch):
        """Test when no PDFs are found."""
        # ARRANGE
        mock_select = MagicMock(return_value=["empty_dir"])
        mock_iter = MagicMock(return_value=[])
        monkeypatch.setattr("cli.commands.convert.select_inputs", mock_select)
        monkeypatch.setattr("cli.commands.convert.iter_pdfs", mock_iter)
        cmd = ConversionCommand()

        # ACT
        result = cmd.run(["empty_dir"])

        # ASSERT
        assert result == 2

    def test_run_conversion_failure(self, monkeypatch):
        """Test handling of conversion failure."""
        # ARRANGE
        _configure_run(
            monkeypatch,
            result=_mock_result(ok=False, error="Conversion failed"),
        )
        cmd = ConversionCommand()

        # ACT
        result = cmd.run(["test_dir"])

        # ASSERT
        assert result == 1

    def test_run_with_flat_option(self, monkeypatch):
        """Test conversion with --flat option."""
        # ARRANGE
        _configure_run(monkeypatch, result=_mock_result())
        cmd = ConversionCommand()

        # ACT
        result = cmd.run(["test_dir", "--flat"])

        # ASSERT
        assert result == 0

    def test_run_with_custom_output(self, tmp_path, monkeypatch):
        """Test conversion with custom output directory."""
        # ARRANGE
        (tmp_path / "test.md").write_text("# Test\n\nContent here.")
        pdf_file = tmp_path / "doc.pdf"
        pdf_file.touch()
        custom_output = tmp_path / "custom_output"
        mock_result = _mock_result()
        mock_convert = _configure_run(monkeypatch, result=mock_result)

        def mock_convert_side_effect(pdf, target, options):
            assert str(target.parent) == str(custom_output)
            return mock_result

        mock_convert.side_effect = mock_convert_side_effect
        cmd = ConversionCommand()

        # ACT
        result = cmd.run(["test_dir", "-o", str(custom_output)])

        # ASSERT
        assert result == 0

    def test_run_with_report_flag(self, monkeypatch):
        """Test conversion with --report flag."""
        # ARRANGE
        _configure_run(monkeypatch, result=_mock_result())
        cmd = ConversionCommand(report=True)

        # ACT
        result = cmd.run(["test_dir"])

        # ASSERT
        assert result == 0

    def test_run_with_quiet_flag(self, monkeypatch):
        """Test conversion with --quiet flag."""
        # ARRANGE
        _configure_run(monkeypatch, result=_mock_result())
        cmd = ConversionCommand(quiet=True)

        # ACT
        result = cmd.run(["test_dir"])

        # ASSERT
        assert result == 0

    def test_output_for_flat(self):
        """Test _output_for with flat=True."""
        # ARRANGE
        cmd = ConversionCommand()
        request = MagicMock()
        request.flat = True
        request.output = Path("outputs")

        # ACT
        output = cmd._output_for(Path("test.pdf"), request, [])

        # ASSERT
        assert output.name == "test.md"

    def test_output_for_nested(self, monkeypatch):
        """Test _output_for with nested directory structure."""
        # ARRANGE
        cmd = ConversionCommand()
        request = MagicMock()
        request.flat = False
        request.output = Path("outputs")
        mock_rel = MagicMock(return_value=Path("subdir/test.pdf"))
        monkeypatch.setattr("cli.commands.convert.relative_output", mock_rel)

        # ACT
        output = cmd._output_for(Path("subdir/test.pdf"), request, [Path("/base")])

        # ASSERT
        assert output.name == "test.md"


class TestConvertCommandEdgeCases:
    """Edge case tests for the convert command."""

    def test_run_with_empty_input_list(self, monkeypatch):
        """Test with empty input list."""
        # ARRANGE
        cmd = ConversionCommand()
        monkeypatch.setattr("cli.commands.convert.select_inputs", MagicMock(return_value=[]))
        monkeypatch.setattr("cli.commands.convert.iter_pdfs", MagicMock(return_value=[]))

        # ACT
        result = cmd.run([])

        # ASSERT
        assert result == 2

    def test_run_with_nonexistent_pdf(self, monkeypatch):
        """Test with non-existent PDF file."""
        # ARRANGE
        _configure_run(
            monkeypatch,
            pdfs=[Path("nonexistent.pdf")],
            roots=[Path(".")],
            result=_mock_result(ok=False, error="File not found"),
        )
        cmd = ConversionCommand()

        # ACT
        result = cmd.run(["nonexistent.pdf"])

        # ASSERT
        assert result == 1

    def test_convert_one_preserves_options(self, monkeypatch):
        """Test that _convert_one passes options correctly."""
        # ARRANGE
        cmd = ConversionCommand()
        request = MagicMock()
        request.options = MagicMock()
        request.options.style = "plain"
        request.options.page_markers = True
        request.options.verbose = True
        mock_result = _mock_result()
        mock_convert = MagicMock(return_value=mock_result)

        def mock_convert_side_effect(pdf, target, options):
            assert options.style == "plain"
            assert options.page_markers is True
            assert options.verbose is True
            return mock_result

        mock_convert.side_effect = mock_convert_side_effect
        monkeypatch.setattr("cli.commands.convert.convert_pdf", mock_convert)

        # ACT
        result = cmd._convert_one(Path("test.pdf"), Path("output.md"), request)

        # ASSERT
        assert result is True


class TestConvertCommandIntegration:
    """Integration tests for the convert command."""

    def test_full_conversion_flow(self, tmp_path, monkeypatch):
        """Test complete conversion flow with mocked dependencies."""
        # ARRANGE
        pdf_dir = tmp_path / "test_pdfs"
        pdf_dir.mkdir()
        (pdf_dir / "test.pdf").touch()
        output_dir = tmp_path / "output"
        mock_result = _mock_result()
        mock_result.markdown = "# Test Document\n\nContent here."
        mock_convert = _configure_run(
            monkeypatch,
            pdfs=[Path("test.pdf")],
            roots=[Path("test_pdfs")],
            result=mock_result,
        )

        def mock_convert_side_effect(pdf, target, options):
            assert target.parent == output_dir
            assert target.suffix == ".md"
            return mock_result

        mock_convert.side_effect = mock_convert_side_effect
        cmd = ConversionCommand()

        # ACT
        result = cmd.run(["test_pdfs/", "-o", str(output_dir)])

        # ASSERT
        assert result == 0

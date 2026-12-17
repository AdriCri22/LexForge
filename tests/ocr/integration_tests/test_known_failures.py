"""Tests del pase condicional de fallos conocidos de la suite OCR."""

from __future__ import annotations

import json

import pytest
from framework import CheckOutcome, FailureSignature, KnownFailures


def _policy(tmp_path, *signatures: FailureSignature) -> KnownFailures:
    path = tmp_path / "known_failures.json"
    path.write_text(
        json.dumps([signature.to_json() for signature in signatures], ensure_ascii=False),
        encoding="utf-8",
    )
    return KnownFailures(path)


class TestKnownFailures:
    """Comportamiento de ``KnownFailures`` ante fallos conocidos y nuevos."""

    def test_identical_known_failure_passes_with_warning(self, tmp_path):
        """Un fallo idéntico al baseline pasa emitiendo un warning."""
        # ARRANGE
        signature = FailureSignature(
            check="sangrias",
            name="pagina",
            compared=8,
            differences=("línea 12: esperado nivel 1",),
            unmatched=("línea 3: Medalla",),
        )
        policy = _policy(tmp_path, signature)
        outcome = CheckOutcome(
            check=signature.check,
            name=signature.name,
            compared=signature.compared,
            differences=list(signature.differences),
            unmatched=list(signature.unmatched),
        )

        # ACT
        decision = policy.decide(outcome)

        # ASSERT
        assert decision.failure == ""
        assert "conditional pass" in decision.warning

    def test_changed_difference_fails(self, tmp_path):
        """Una diferencia distinta de la guardada hace fallar el test."""
        # ARRANGE
        signature = FailureSignature(
            check="huecos",
            name="pagina",
            compared=10,
            differences=("diferencia antigua",),
            unmatched=(),
        )
        policy = _policy(tmp_path, signature)
        outcome = CheckOutcome(
            check=signature.check,
            name=signature.name,
            compared=signature.compared,
            differences=["diferencia nueva"],
            unmatched=[],
        )

        # ACT
        decision = policy.decide(outcome)

        # ASSERT
        assert decision.warning == ""
        assert "cambió respecto a known_failures.json" in decision.failure
        assert "+ diferencia nueva" in decision.failure

    def test_new_unregistered_failure_fails(self, tmp_path):
        """Un fallo que no está en el baseline falla y se explica."""
        # ARRANGE
        policy = _policy(tmp_path)
        outcome = CheckOutcome(
            check="texto",
            name="pagina_nueva",
            compared=12,
            differences=["línea 1: falta texto"],
            message="Faltan 1 de 12 líneas.",
        )

        # ACT
        decision = policy.decide(outcome)

        # ASSERT
        assert decision.warning == ""
        assert "no registrado en known_failures.json" in decision.failure
        assert "Faltan 1 de 12 líneas." in decision.failure

    def test_changed_compared_count_fails(self, tmp_path):
        """Cambiar el número de elementos comparados cambia la condición."""
        # ARRANGE
        signature = FailureSignature(
            check="texto",
            name="pagina",
            compared=10,
            differences=("misma diferencia",),
            unmatched=(),
        )
        policy = _policy(tmp_path, signature)
        outcome = CheckOutcome(
            check=signature.check,
            name=signature.name,
            compared=11,
            differences=list(signature.differences),
            unmatched=[],
        )

        # ACT
        decision = policy.decide(outcome)

        # ASSERT
        assert decision.warning == ""
        assert "Comparados: esperado 10, actual 11" in decision.failure

    @pytest.mark.parametrize(
        "label",
        ["NUEVO", "PERSISTE", "PERSISTE (lectura distinta)", "SIN HISTORIAL"],
    )
    def test_history_labels_do_not_change_text_signature(self, tmp_path, label):
        """Las etiquetas del historial no cuentan como cambio de condición."""
        # ARRANGE
        signature = FailureSignature(
            check="texto",
            name="pagina",
            compared=5,
            differences=("línea 88: esperado a | leído b",),
            unmatched=(),
        )
        policy = _policy(tmp_path, signature)
        outcome = CheckOutcome(
            check=signature.check,
            name=signature.name,
            compared=signature.compared,
            differences=[f"línea 88 [{label}]: esperado a | leído b"],
            unmatched=[],
        )

        # ACT
        decision = policy.decide(outcome)

        # ASSERT
        assert decision.failure == ""
        assert "conditional pass" in decision.warning

    def test_fixed_known_failure_passes_with_cleanup_warning(self, tmp_path):
        """Si un fallo conocido ya no ocurre, pasa avisando de limpiar el baseline."""
        # ARRANGE
        signature = FailureSignature(
            check="sangrias",
            name="pagina",
            compared=8,
            differences=("diferencia antigua",),
            unmatched=(),
        )
        policy = _policy(tmp_path, signature)
        outcome = CheckOutcome(
            check=signature.check,
            name=signature.name,
            compared=signature.compared,
            differences=[],
            unmatched=[],
        )

        # ACT
        decision = policy.decide(outcome)

        # ASSERT
        assert decision.failure == ""
        assert "ya no se reproduce" in decision.warning

    def test_unknown_passing_outcome_has_no_decision(self, tmp_path):
        """Un test que pasa y no está en el baseline no genera avisos."""
        # ARRANGE
        policy = _policy(tmp_path)
        outcome = CheckOutcome(check="texto", name="pagina", compared=4, differences=[])

        # ACT
        decision = policy.decide(outcome)

        # ASSERT
        assert decision.warning == ""
        assert decision.failure == ""

    def test_invalid_baseline_raises(self, tmp_path):
        """Un baseline con JSON inválido falla con un error claro."""
        # ARRANGE
        path = tmp_path / "known_failures.json"
        path.write_text("{no es json", encoding="utf-8")

        # ACT
        with pytest.raises(ValueError) as exc_info:
            KnownFailures(path)

        # ASSERT
        assert "JSON inválido" in str(exc_info.value)

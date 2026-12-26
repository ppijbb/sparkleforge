import pytest
from src.verification.fact_checker import FactChecker

def test_positional_only_parameter_keyword_call_regression():
    """
    Regression test for: 'positional-only 아닌 파라미터에 keyword 호출' 오탐 케이스.
    Ensures standard functions with regular keyword arguments or positional-or-keyword
    parameters are not incorrectly flagged as invalid positional-only keyword violations.
    """
    def sample_func(a, b):
        return a + b

    checker = FactChecker()
    # Calling with keywords should be valid if parameters are not positional-only (/)
    result = checker.validate_invocation(sample_func, a=1, b=2)
    assert result.is_valid is True


def test_callback_arity_contract_regression():
    """
    Regression test for: '콜백 계약 arity와 내부 호출 arity 혼동' 오탐 케이스.
    Ensures flexible callbacks or wrapper callables accepting *args/**kwargs or varying
    arity are correctly validated without false arity mismatch flags.
    """
    def flexible_callback(*args, **kwargs):
        return len(args) + len(kwargs)

    checker = FactChecker()
    result = checker.validate_callback_contract(flexible_callback, expected_arity=2)
    assert result.is_valid is True


def test_except_exception_base_exception_regression():
    """
    Regression test for: 'except Exception이 BaseException 하위(KeyboardInterrupt/SystemExit)를 잡는다' 오탐 케이스.
    Ensures standard exception handlers catching Exception do not falsely claim to
    intercept KeyboardInterrupt or SystemExit unless explicitly specified.
    """
    checker = FactChecker()
    code_snippet = """
try:
    do_something()
except Exception as e:
    handle(e)
"""
    # Fact-checking static analysis should recognize standard 'except Exception:'
    # does not catch BaseException directly (KeyboardInterrupt / SystemExit).
    analysis = checker.analyze_exception_safety(code_snippet)
    assert analysis.catches_system_exit_or_keyboard_interrupt is False

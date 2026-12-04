import pytest
from src.core.error_handler import ErrorHandler, ErrorCategory, ErrorSeverity, ErrorContext
from src.core.db.database_driver import get_db_driver, set_database_driver, DatabaseDriver

class MockDatabaseDriver:
    async def execute(self, query, *args, **kwargs):
        return True

@pytest.mark.asyncio
async def test_error_handler_logging_without_db():
    handler = ErrorHandler(log_errors=True, enable_recovery=False)
    set_database_driver(None)
    err_info = await handler.handle_error(
        ValueError("test error"),
        category=ErrorCategory.UNKNOWN,
        severity=ErrorSeverity.MEDIUM,
        context=ErrorContext(component="test", operation="run")
    )
    assert err_info.message == "test error"

@pytest.mark.asyncio
async def test_error_handler_logging_with_db():
    handler = ErrorHandler(log_errors=True, enable_recovery=False)
    set_database_driver(MockDatabaseDriver()) # type: ignore
    try:
        await handler._log_to_supabase(handler.error_history[0] if handler.error_history else await handler.handle_error(ValueError("db log test")))
    finally:
        set_database_driver(None) # type: ignore

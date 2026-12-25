@echo off
pushd "%~dp0"
if "%1"=="clean" (
    python -c "import shutil; shutil.rmtree('build', ignore_errors=True)"
) else (
    python build_docs.py
)
set result=%errorlevel%
popd
exit /b %result%

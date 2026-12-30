# Starts Open Search on http://127.0.0.1:8790 (stop it with Ctrl+C).
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
& .\.venv\Scripts\python.exe -m uvicorn open_search.app:app --host 127.0.0.1 --port 8790 --env-file open-search\.env

@echo off
rem Pauses the training queue (progress is kept in checkpoints, at most ~15 min lost).
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'sp_queue.sh|sp\.train_|sp\.eval|sp\.gpumon' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"
del /q D:\Projects\LLM\checkpoints\queue.pid 2>nul
echo idle> D:\Projects\LLM\checkpoints\current_stage.txt
echo Training queue paused.

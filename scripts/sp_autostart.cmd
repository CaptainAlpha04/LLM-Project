@echo off
rem Copied to the Windows Startup folder as "LLM training queue.cmd" so it runs at logon.
rem Resumes the semester-project GPU queue in a hidden window (no console to close by accident).
rem Does nothing if the queue is already running or finished. Log: D:\Projects\LLM\data\sp\queue.log
rem Pause: run scripts\sp_stop.cmd. Remove auto-start by deleting this file from shell:startup.
powershell -NoProfile -WindowStyle Hidden -Command "Start-Process -FilePath 'C:\Program Files\Git\bin\bash.exe' -ArgumentList 'scripts/sp_queue.sh' -WorkingDirectory 'D:\Projects\LLM' -WindowStyle Hidden"

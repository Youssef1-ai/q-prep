# Restart-on-failure supervisor for the full Q-PREP study.
#
# The study is trained model-by-model and every finished model is checkpointed,
# so `evaluate.py --resume` can pick up exactly where an interrupted attempt
# stopped.  This loop exists because the study takes several hours on a laptop
# and an external process kill should cost at most one in-flight model rather
# than the whole run.
#
# Launch it detached from any shell (see README) and watch full_run.log.

$ErrorActionPreference = 'Continue'

$Root = 'F:\Work\ISEF'
$Log = Join-Path $Root 'full_run.log'
$SupervisorLog = Join-Path $Root 'supervisor.log'
$Done = Join-Path $Root 'results_revised\metrics.json'

Set-Location $Root

function Write-Supervisor([string]$Message) {
    # stdout of this script is redirected to supervisor.log by the launcher;
    # writing the file from here as well would fight that handle.
    Write-Output "[supervisor] $Message"
}

Write-Supervisor "supervisor started (pid $PID) at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"

for ($attempt = 1; $attempt -le 40; $attempt++) {
    Write-Supervisor "attempt ${attempt}: python -u evaluate.py --epochs 160 --patience 12 --resume"

    # Run python through cmd so its raw stdout/stderr bytes are appended to the
    # log.  PowerShell redirection would re-encode native output as UTF-16 and
    # make the log unreadable.
    & cmd.exe /c "python -u evaluate.py --epochs 160 --patience 12 --resume >> `"$Log`" 2>&1"
    $code = $LASTEXITCODE

    Write-Supervisor "attempt ${attempt}: python exited with code $code at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"

    if (Test-Path $Done) {
        Write-Supervisor "results_revised\metrics.json present - study complete"
        break
    }

    Write-Supervisor "study incomplete - restarting in 20 s"
    Start-Sleep -Seconds 20
}

Write-Supervisor "supervisor exiting at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"

# Logs Windows free RAM + GPU temp every 10 s; stops WSL if available RAM < 1.2 GB or GPU >= 85 C. Ends when STOP_WATCHDOG exists.
param([string]$Distro = "robotlearn")   # name of the WSL distribution to stop
$log = Join-Path $PSScriptRoot "runs\watchdog.csv"; $flag = Join-Path $PSScriptRoot "STOP_WATCHDOG"
Remove-Item $flag -ErrorAction SilentlyContinue
"time,free_gb,gpu_c,gpu_util" | Out-File $log -Encoding utf8
while (-not (Test-Path $flag)) {
  $free = (Get-Counter "\Memory\Available MBytes").CounterSamples[0].CookedValue / 1024   # available = free + reclaimable cache (Task Manager)
  $g = (& nvidia-smi --query-gpu=temperature.gpu,utilization.gpu --format=csv,noheader,nounits) -split ",\s*"
  "{0},{1:N2},{2},{3}" -f (Get-Date -Format HH:mm:ss), $free, $g[0], $g[1] | Out-File $log -Append -Encoding utf8
  if ($free -lt 1.2 -or [int]$g[0] -ge 85) { "EMERGENCY STOP free=$free temp=$($g[0])" | Out-File $log -Append -Encoding utf8; wsl --terminate $Distro; break }
  Start-Sleep -Seconds 10
}

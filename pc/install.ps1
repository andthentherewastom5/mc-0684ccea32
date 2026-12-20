# Installs the Med Check PC overlay: copies it to a folder in your user profile,
# makes it start with Windows, and starts it now.
$ErrorActionPreference = 'Stop'
$dir = Join-Path $env:USERPROFILE 'MedCheck'
New-Item -ItemType Directory -Force $dir | Out-Null
$script = Join-Path $dir 'medcheck_overlay.py'
# stop a copy that is already running, so the new one replaces it
Get-CimInstance Win32_Process -Filter "Name='pythonw.exe'" |
  Where-Object { $_.CommandLine -like '*medcheck_overlay.py*' } |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Copy-Item (Join-Path $PSScriptRoot 'medcheck_overlay.py') $script -Force

$pyw = (Get-Command pythonw).Source
$lnk = Join-Path ([Environment]::GetFolderPath('Startup')) 'MedCheck.lnk'
$s = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk)
$s.TargetPath = $pyw
$s.Arguments = '"' + $script + '"'
$s.WorkingDirectory = $dir
$s.Save()

Write-Host "Installed:        $script"
Write-Host "Startup shortcut: $lnk"
Write-Host '--- what it currently sees ---'
& python $script --status

Start-Process $pyw -ArgumentList ('"' + $script + '"') -WorkingDirectory $dir
Write-Host 'Started in the background.'

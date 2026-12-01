# Build the Windows installer:  powershell -ExecutionPolicy Bypass -File packaging\build.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$ver = (python -c "from shapespro.version import __version__ as v; print(v)").Trim()
python -m PyInstaller packaging\ShapeSpro.spec --noconfirm --distpath build\dist --workpath build\work
if ($LASTEXITCODE) { throw "PyInstaller failed" }
$iscc = @("${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe", "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw "Inno Setup 6 not found (https://jrsoftware.org/isinfo.php)" }
& $iscc packaging\ShapeSpro.iss "/DAppVersion=$ver"
if ($LASTEXITCODE) { throw "Inno Setup failed" }
Get-ChildItem build\installer\*.exe | Format-Table Name, @{n="MB";e={[math]::Round($_.Length/1MB)}}

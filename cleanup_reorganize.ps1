$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

# 1) Ensure docs folder exists
if (!(Test-Path .\docs)) { New-Item -ItemType Directory -Path .\docs | Out-Null }

# 2) Move docs into docs/ (copy+remove style)
$docFiles = @(
  'API_REFERENCE.md',
  'ARCHITECTURE.md',
  'FILE_INDEX.md',
  'IMPLEMENTATION_COMPLETE.md',
  'PROJECT_SUMMARY.md',
  'USER_GUIDE.md'
)
foreach ($f in $docFiles) {
  if (Test-Path ".\$f") {
    Copy-Item ".\$f" ".\docs\$f" -Force
    Remove-Item ".\$f" -Force
  }
}

# 3) Remove runtime artifacts
Get-ChildItem -Path . -Recurse -Directory -Filter __pycache__ -ErrorAction SilentlyContinue |
  ForEach-Object { Remove-Item $_.FullName -Recurse -Force }
Get-ChildItem -Path . -Recurse -File -Include *.pyc,*.pyo -ErrorAction SilentlyContinue |
  ForEach-Object { Remove-Item $_.FullName -Force }
if (Test-Path .\logs\system.log) { Remove-Item .\logs\system.log -Force }
if ((Test-Path .\logs) -and -not (Get-ChildItem .\logs -Force | Select-Object -First 1)) {
  Remove-Item .\logs -Force
}

Write-Host 'cleanup finished.'


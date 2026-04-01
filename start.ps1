param(
    [string]$GitHubToken = '',
    [string]$OpenAIKey = '',
    [switch]$InstallDeps
)

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

function Load-DotEnv {
    param([string]$Path)

    if (-not (Test-Path -Path $Path)) {
        return
    }

    foreach ($raw in Get-Content -Path $Path) {
        $line = $raw.Trim()
        if ($line.Length -eq 0 -or $line.StartsWith('#')) {
            continue
        }

        $pair = $line -split '=', 2
        if ($pair.Count -ne 2) {
            continue
        }

        $key = $pair[0].Trim()
        $value = $pair[1].Trim()
        $value = $value.Trim('"')
        $value = $value.Trim("'")

        if ($key.Length -gt 0) {
            Set-Item -Path ('Env:' + $key) -Value $value
        }
    }
}

Load-DotEnv -Path '.env'

if ($GitHubToken) {
    $env:GITHUB_TOKEN = $GitHubToken
}
if ($OpenAIKey) {
    $env:OPENAI_API_KEY = $OpenAIKey
}

if (-not (Test-Path -Path '.\.venv\Scripts\python.exe')) {
    throw 'Missing .venv\Scripts\python.exe. Create virtual env first.'
}

if (-not $env:LOCAL_WHISPER_MODEL) {
    $env:LOCAL_WHISPER_MODEL = Join-Path -Path $PSScriptRoot -ChildPath 'models/faster-whisper-tiny'
}

if ($InstallDeps) {
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
}

Write-Host '=== Runtime Env Check ==='
Write-Host "LOCAL_WHISPER_MODEL: $($env:LOCAL_WHISPER_MODEL)"
Write-Host "GITHUB_TOKEN set: $([bool]$env:GITHUB_TOKEN)"
Write-Host "OPENAI_API_KEY set: $([bool]$env:OPENAI_API_KEY)"
Write-Host '========================='

.\.venv\Scripts\python.exe .\api_demo.py



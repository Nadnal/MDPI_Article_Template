param(
    [string]$RepoUrl = "https://github.com/Nadnal/MDPI_Article_Template.git"
)

$ErrorActionPreference = "Stop"

Write-Host "[1/6] Enter project directory..."
Set-Location "$PSScriptRoot"

Write-Host "[2/6] Ensure .gitignore exists and has required rules..."
$gitignorePath = Join-Path $PSScriptRoot ".gitignore"
if (-not (Test-Path $gitignorePath)) {
    New-Item -Path $gitignorePath -ItemType File | Out-Null
}

$requiredRules = @(
    ".venv/",
    "venv/",
    "env/",
    "__pycache__/",
    "*.pyc",
    "logs/",
    "models/",
    "*.pt",
    "*.bin"
)

$current = Get-Content $gitignorePath -ErrorAction SilentlyContinue
foreach ($rule in $requiredRules) {
    if ($current -notcontains $rule) {
        Add-Content -Path $gitignorePath -Value $rule
    }
}

Write-Host "[3/6] Recreate Git repository history (keeps files, removes old commits)..."
if (Test-Path (Join-Path $PSScriptRoot ".git")) {
    Remove-Item -Recurse -Force (Join-Path $PSScriptRoot ".git")
}

git init | Out-Host
git branch -M main | Out-Host

Write-Host "[4/6] Create clean initial commit..."
git add . | Out-Host
git commit -m "Initial clean commit" | Out-Host

Write-Host "[5/6] Configure remote origin..."
$hasOrigin = (git remote) -contains "origin"
if ($hasOrigin) {
    git remote set-url origin $RepoUrl | Out-Host
} else {
    git remote add origin $RepoUrl | Out-Host
}

Write-Host "[6/6] Push to GitHub..."
git push -u origin main | Out-Host

Write-Host "Done. If push fails due to network, retry after enabling proxy/VPN and run: git push -u origin main"


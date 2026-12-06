[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Model,

    [string]$Overlay = '',
    [int]$Port = 8080,
    [int]$MaxContext = 8192,
    [int]$DraftTokens = 7,
    [double]$MinP = 0.7,
    [string]$KvDtype = 'rk4v4',
    [int]$PrefillChunk = 4096,

    [switch]$SmallVram,
    [int]$ExpertCacheMiB = 6144,
    [string]$ExpertProfile = '',

    [switch]$DryRun,
    [string[]]$ExtraArgs = @()
)

$ErrorActionPreference = 'Stop'

if ([string]::IsNullOrWhiteSpace($Overlay)) {
    $candidate = Join-Path $PSScriptRoot 'overlays\Qwen4-35B-A3B-proposal-65k.ninfer'
    if (Test-Path -LiteralPath $candidate) {
        $Overlay = $candidate
    }
}

$cli = @(
    $Model,
    '--host', '127.0.0.1',
    '--port', "$Port",
    '--max-context', "$MaxContext",
    '--kv-capacity', "$MaxContext",
    '--max-concurrency', '1',
    '--kv-dtype', $KvDtype,
    '--gdn-state-fp16',
    '--prefill-cublas',
    '--prefill-chunk', "$PrefillChunk",
    '--spec', 'dflash2',
    '--draft-tokens', "$DraftTokens",
    '--draft-min-p', "$MinP",
    '--lm-head-draft'
)

if (-not [string]::IsNullOrWhiteSpace($Overlay)) {
    if (-not (Test-Path -LiteralPath $Overlay)) {
        throw "Overlay not found: $Overlay"
    }
    $cli += @('--artifact-overlay', $Overlay)
}

if ($SmallVram) {
    $cli += @('--expert-residency', 'host', '--expert-cache-mib', "$ExpertCacheMiB")
    if (-not [string]::IsNullOrWhiteSpace($ExpertProfile)) {
        $cli += @('--expert-profile', $ExpertProfile)
    }
}

if ($ExtraArgs.Count -gt 0) {
    $cli += $ExtraArgs
}

if ($DryRun) {
    Write-Output ($cli -join ' ')
    exit 0
}

$exe = Join-Path $PSScriptRoot 'ninfer-serve.exe'
if (-not (Test-Path -LiteralPath $exe)) {
    throw "ninfer-serve.exe not found beside this script: $PSScriptRoot"
}

& $exe @cli
exit $LASTEXITCODE

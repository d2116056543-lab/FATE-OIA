param(
    [Parameter(Mandatory=$true)][ValidatePattern('^[0-9a-f]{40}$')][string]$Commit,
    [string]$Python='E:/Anaconda/envs/sbw39/python.exe',
    [string]$Root='D:/FATE_CI26',
    [string]$RunName='full16082',
    [string]$Version='v8',
    [switch]$Benchmark,
    [switch]$Preflight,
    [switch]$Resume
)
$ErrorActionPreference='Stop'
if ($RunName -notmatch '^[a-zA-Z0-9_-]+$' -or $Version -notmatch '^[a-zA-Z0-9_-]+$') { throw 'Invalid run or version name' }
if ($Resume -and ($Benchmark -or $Preflight)) { throw 'Cannot change the benchmark or gate on resume' }
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUNBUFFERED='1'
$env:PYTHONUTF8='1'
$null=New-Item -ItemType Directory -Path $Root -Force
$env:TEMP=$Root
$env:TMP=$Root
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    if ($Benchmark) {
        if (Test-Path "$Root/bench/speed.json") { throw 'Refusing to replace an existing benchmark' }
        & $Python -B -u -m fate_oia.engine.ci26_bench "$Root/bench"
        if ($LASTEXITCODE) { throw "Benchmark failed: $LASTEXITCODE" }
    }
    $common=@('--speed',"$Root/bench/speed.json",'--gate',"$Root/gate_$Version.json",'--commit',$Commit)
    if ($Preflight) {
        & $Python -B -u -m fate_oia.engine.train_ci26 @common --root "$Root/smoke_$Version" --smoke
        if ($LASTEXITCODE) { throw "Preflight failed: $LASTEXITCODE" }
    }
    $extra=@()
    if ($Resume) {
        if (-not (Test-Path "$Root/$RunName/checkpoint_latest.pth")) { throw 'Missing checkpoint' }
        $extra+= '--resume'
    }
    & $Python -B -u -m fate_oia.engine.train_ci26 @common --root "$Root/$RunName" @extra
    if ($LASTEXITCODE) { throw "Training failed: $LASTEXITCODE" }
    if (-not (Test-Path "$Root/$RunName/COMPLETE.json")) { throw 'Inspect FINISHED.json for inactive reader' }
} finally {
    Pop-Location
}

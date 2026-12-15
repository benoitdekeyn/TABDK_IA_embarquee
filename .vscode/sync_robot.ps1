param([string]$FilePath = '')

. (Join-Path $PSScriptRoot 'config.ps1')
$repoRoot = Resolve-Path (Join-Path $PSScriptRoot '..')
$src = Join-Path $repoRoot $localRoot

# Si un fichier précis est passé (RunOnSave), on ne synchronise que son package pour éviter de toucher les timestamps des autres (ex: recompilation C++ raspicam_node).
$targetPackages = $packages
if ($FilePath) {
    $resolvedFile = [System.IO.Path]::GetFullPath($FilePath)
    $matched = @($packages | Where-Object {
        $pkgPath = [System.IO.Path]::GetFullPath((Join-Path $src $_)) + [System.IO.Path]::DirectorySeparatorChar
        $resolvedFile.StartsWith($pkgPath, [System.StringComparison]::OrdinalIgnoreCase)
    })
    if ($matched.Count -gt 0) {
        $targetPackages = $matched
    } else {
        Write-Host "Skip sync : fichier hors des packages configurés ($FilePath)"
        exit 0
    }
}

$mutex = New-Object System.Threading.Mutex($false, 'Local\TABDKRobotSyncTP3')
$locked = $false
try {
    try {
        $locked = $mutex.WaitOne([TimeSpan]::FromMinutes(5))
    } catch [System.Threading.AbandonedMutexException] {
        $locked = $true
    }
    if (-not $locked) {
        throw "Synchronisation impossible : une autre synchronisation est toujours en cours."
    }

    # Miroir complet de chaque package configuré dans TP3/ vers ~/catkin_ws/src/<pkg>
    foreach ($pkg in $targetPackages) {
        $pkgSrc = Join-Path $src $pkg
        if (-not (Test-Path $pkgSrc)) {
            Write-Host "Skip $pkg : dossier local introuvable ($pkgSrc)"
            continue
        }
        $nonEmpty = Get-ChildItem -Path $pkgSrc -Force | Where-Object { $_.Name -ne '.gitkeep' }
        if (-not $nonEmpty) {
            Write-Host "Skip $pkg : dossier local vide ($pkgSrc) — dézippe le package ici pour activer la sync."
            continue
        }

        $pkgDir = "$($cfg.catkinSrc)/$pkg"
        Write-Host "Sync en cours : $pkg -> $robot`:$pkgDir ..."
        $remoteCmd = "mkdir -p $pkgDir && find $pkgDir -mindepth 1 -delete && tar -xzf - -C $pkgDir && find $pkgDir -type f -name '*.py' -exec chmod +x {} +"
        cmd /c "tar -C `"$pkgSrc`" --exclude=.git --exclude=__pycache__ --exclude=.gitkeep -czf - . | ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 $robot `"$remoteCmd`""
        if ($LASTEXITCODE -ne 0) {
            throw "Sync ECHEC de $pkg (code $LASTEXITCODE)"
        }
        Write-Host "Sync OK -> $robot`:$pkgDir (scripts .py rendus exécutables)"
    }
} finally {
    if ($locked) {
        $mutex.ReleaseMutex()
    }
    $mutex.Dispose()
}
exit 0

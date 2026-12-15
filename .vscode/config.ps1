$cfg = @(Get-Content (Join-Path $PSScriptRoot 'robot.config.json') -Raw | ConvertFrom-Json)[0]
$robot = "$($cfg.username)@$($cfg.host)"
$localRoot = if ($cfg.localRoot) { $cfg.localRoot } else { '.' }
$packages = if ($cfg.packages) { @($cfg.packages) } elseif ($cfg.package) { @($cfg.package) } else { @() }
$runCommand = if ($cfg.runCommand) { $cfg.runCommand } else { './run_robot_rpi.sh 1' }
$env:DISPLAY = $cfg.display

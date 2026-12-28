<#
.SYNOPSIS
    Runs a command while preventing Windows from going to sleep (display may still turn off).
.EXAMPLE
    .\run-awake.ps1 "wsl -d Ubuntu -u root -- bash -lc 'cd /mnt/c/... && ...'"
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Command
)

Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
public static extern uint SetThreadExecutionState(uint esFlags);
'@

$ES_CONTINUOUS      = [uint32]'0x80000000'
$ES_SYSTEM_REQUIRED = [uint32]'0x00000001'

try {
    [void][Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
    Write-Host "[run-awake] Sleep prevention enabled (display may still turn off)."
    Invoke-Expression $Command
}
finally {
    [void][Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS)
    Write-Host "[run-awake] Normal Windows sleep policy restored."
}

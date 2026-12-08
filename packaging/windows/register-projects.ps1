[CmdletBinding()]
param(
    [string]$Executable = (Join-Path $PSScriptRoot 'dewarper.exe'),
    [switch]$Unregister
)
$ErrorActionPreference = 'Stop'
if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) {
    throw 'Project registration must run on Windows.'
}
$projectId = 'org.dbmiller.dewarper.Project'
$applicationKey = 'Software\org.dbmiller.dewarper'
$projectIcon = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'Dewarper\project.ico'
$classes = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Software\Classes')
$settings = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey($applicationKey)
$registered = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Software\RegisteredApplications')

function Set-RegistryText($Root, [string]$Path, [string]$Name, [string]$Value) {
    $key = $Root.CreateSubKey($Path)
    try { $key.SetValue($Name, $Value, [Microsoft.Win32.RegistryValueKind]::String) }
    finally { $key.Dispose() }
}
try {
    if ($Unregister) {
        foreach ($extension in @('.dewarper', '.dewarp')) {
            $key = $classes.OpenSubKey($extension, $true)
            $backup = $settings.OpenSubKey("AssociationBackup\$extension")
            if ($null -ne $key) {
                try {
                    if ($key.GetValue('') -eq $projectId) {
                        if ($null -ne $backup -and $backup.GetValue('HadDefault', 0) -eq 1) {
                            $key.SetValue('', [string]$backup.GetValue('PreviousDefault', ''))
                        } else { $key.DeleteValue('', $false) }
                    }
                    $openWith = $key.OpenSubKey('OpenWithProgids', $true)
                    if ($null -ne $openWith) {
                        try { $openWith.DeleteValue($projectId, $false) }
                        finally { $openWith.Dispose() }
                    }
                } finally { $key.Dispose() }
            }
            if ($null -ne $backup) { $backup.Dispose() }
        }
        $classes.DeleteSubKeyTree($projectId, $false)
        $classes.DeleteSubKeyTree('Applications\dewarper.exe', $false)
        $registered.DeleteValue('Dewarper', $false)
        $settings.DeleteSubKeyTree('Capabilities', $false)
        $settings.DeleteSubKeyTree('AssociationBackup', $false)
        Remove-Item -LiteralPath $projectIcon -Force -ErrorAction SilentlyContinue
        Write-Host 'Removed Dewarper project registration for the current user.'
    } else {
        $Executable = (Resolve-Path -LiteralPath $Executable).Path
        if ([IO.Path]::GetExtension($Executable) -ne '.exe') { throw 'Expected dewarper.exe.' }
        $command = '"' + $Executable + '" "%1"'
        Set-RegistryText $classes $projectId '' 'Dewarper project'
        Set-RegistryText $classes $projectId 'FriendlyTypeName' ('@' + $Executable + ',-101')
        $classes.DeleteSubKeyTree("$projectId\DefaultIcon", $false)
        Set-RegistryText $classes "$projectId\shell\open\command" '' $command
        Set-RegistryText $classes 'Applications\dewarper.exe' 'FriendlyAppName' 'Dewarper'
        Set-RegistryText $classes 'Applications\dewarper.exe\shell\open\command' '' $command
        Set-RegistryText $settings 'Capabilities' 'ApplicationName' 'Dewarper'
        Set-RegistryText $settings 'Capabilities' 'ApplicationDescription' ('@' + $Executable + ',-102')
        foreach ($extension in @('.dewarper')) {
            $key = $classes.CreateSubKey($extension)
            $backup = $settings.CreateSubKey("AssociationBackup\$extension")
            try {
                if ($null -eq $backup.GetValue('HadDefault')) {
                    $hadDefault = $key.GetValueNames() -contains ''
                    $backup.SetValue('HadDefault', [int]$hadDefault)
                    if ($hadDefault) { $backup.SetValue('PreviousDefault', [string]$key.GetValue('')) }
                }
                $key.SetValue('', $projectId)
            } finally { $key.Dispose(); $backup.Dispose() }
            Set-RegistryText $classes "$extension\OpenWithProgids" $projectId ''
            Set-RegistryText $classes 'Applications\dewarper.exe\SupportedTypes' $extension ''
            Set-RegistryText $settings 'Capabilities\FileAssociations' $extension $projectId
        }
        $registered.SetValue('Dewarper', "$applicationKey\Capabilities")
        Write-Host 'Registered .dewarper projects for the current user.'
        Write-Host 'If another application is your saved default, select Dewarper in Windows Default Apps.'
    }
} finally { $classes.Dispose(); $settings.Dispose(); $registered.Dispose() }
if (-not ('DewarperAssociationRefresh' -as [type])) {
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class DewarperAssociationRefresh {
    [DllImport("shell32.dll")]
    public static extern void SHChangeNotify(uint eventId, uint flags, IntPtr item1, IntPtr item2);
}
'@
}
[DewarperAssociationRefresh]::SHChangeNotify(0x08000000, 0, [IntPtr]::Zero, [IntPtr]::Zero)

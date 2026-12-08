[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$VcpkgRoot,
    [Parameter(Mandatory=$true)][string]$ImageMagickCache,
    [Parameter(Mandatory=$true)][string]$ImageMagickNotices,
    [string]$BuildDirectory = 'build-windows-x64',
    [string]$Version = ''
)
$ErrorActionPreference = 'Stop'
if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) { throw 'A Windows x64 build host is required.' }
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$releaseVersion = (Get-Content -LiteralPath (Join-Path $root 'VERSION') -Raw).Trim()
if ($Version -and $Version -ne $releaseVersion) {
    throw "Version must match the source release: $releaseVersion"
}
$Version = $releaseVersion
$VcpkgRoot = (Resolve-Path -LiteralPath $VcpkgRoot).Path
$ImageMagickCache = (Resolve-Path -LiteralPath $ImageMagickCache).Path
$ImageMagickNotices = (Resolve-Path -LiteralPath $ImageMagickNotices).Path
$build = [IO.Path]::GetFullPath((Join-Path $root $BuildDirectory))
$toolchain = Join-Path $VcpkgRoot 'scripts/buildsystems/vcpkg.cmake'
if (!(Test-Path -LiteralPath $toolchain)) { throw 'VcpkgRoot is not a bootstrapped vcpkg checkout.' }
Get-Command cl.exe, cmake.exe, ninja.exe, dumpbin.exe, python.exe -ErrorAction Stop | Out-Null
function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed ($LASTEXITCODE)" }
}
$triplet = 'x64-windows-static-win10'
$tripletDirectory = Join-Path $PSScriptRoot 'triplets'
$windowsTarget = '/D_WIN32_WINNT=0x0A00 /DWINVER=0x0A00 /DNTDDI_VERSION=0x0A000000'
Invoke-Checked cmake.exe @('-S', $root, '-B', $build, '-G', 'Ninja', '-C', $ImageMagickCache,
    '-DCMAKE_BUILD_TYPE=Release', "-DCMAKE_TOOLCHAIN_FILE=$toolchain",
    "-DVCPKG_MANIFEST_DIR=$PSScriptRoot", "-DVCPKG_TARGET_TRIPLET=$triplet",
    "-DVCPKG_OVERLAY_TRIPLETS=$tripletDirectory",
    "-DCMAKE_C_FLAGS_INIT=$windowsTarget", "-DCMAKE_CXX_FLAGS_INIT=$windowsTarget",
    '-DDEWARPER_WINDOWS_SUBSYSTEM_VERSION=10.00',
    '-DDEWARPER_STATIC_RUNTIME=ON', '-DDEWARPER_BUILD_GUI=ON', '-DBUILD_TESTING=OFF',
    '-DDEWARPER_GPU=OFF', '-DDEWARPER_ML=OFF', '-DCMAKE_DISABLE_FIND_PACKAGE_PkgConfig=ON')
$notices = Join-Path $build 'notices'
Invoke-Checked python.exe @((Join-Path $PSScriptRoot 'msvc-notices.py'),
    '--share', (Join-Path $build "vcpkg_installed/$triplet/share"),
    '--imaging-notices', $ImageMagickNotices, '--output', $notices)
Invoke-Checked cmake.exe @('-S', $root, '-B', $build,
    "-DDEWARPER_ACKNOWLEDGMENTS_HEADER=$notices/acknowledgments.hpp")
Invoke-Checked cmake.exe @('--build', $build, '--parallel')
$artifactVersion = $Version.ToLowerInvariant()
$out = Join-Path $root "output/packages/dewarper-$artifactVersion-windows-amd64-portable"
$buildInfo = Join-Path $root "output/packages/windows-amd64-build-info"
New-Item -ItemType Directory -Force -Path $buildInfo | Out-Null
if (Test-Path -LiteralPath $out) { throw "Output already exists: $out" }
New-Item -ItemType Directory -Path $out | Out-Null
$systemLibraries = @(
    'advapi32.dll', 'bcrypt.dll', 'cabinet.dll', 'comctl32.dll', 'comdlg32.dll',
    'crypt32.dll', 'd2d1.dll', 'd3d11.dll', 'd3d12.dll', 'dcomp.dll', 'dnsapi.dll',
    'dwmapi.dll', 'dwrite.dll', 'dxgi.dll', 'gdi32.dll', 'gdiplus.dll',
    'imm32.dll', 'iphlpapi.dll', 'kernel32.dll', 'kernelbase.dll', 'mpr.dll',
    'msimg32.dll', 'mswsock.dll', 'netapi32.dll', 'normaliz.dll', 'ntdll.dll',
    'ole32.dll', 'oleacc.dll', 'oleaut32.dll', 'opengl32.dll', 'powrprof.dll',
    'propsys.dll', 'rpcrt4.dll', 'secur32.dll', 'setupapi.dll', 'shell32.dll',
    'shcore.dll', 'shlwapi.dll', 'user32.dll', 'userenv.dll', 'usp10.dll',
    'uxtheme.dll', 'version.dll', 'windowscodecs.dll', 'winhttp.dll',
    'wininet.dll', 'winmm.dll', 'winspool.drv', 'wintrust.dll', 'wldap32.dll',
    'ws2_32.dll', 'wsock32.dll', 'wtsapi32.dll'
)
$executables = @('autodewarp.exe', 'autodewarp-batch.exe', 'dewarper.exe')
foreach ($name in $executables) {
    $exe = Join-Path $build $name
    $dependencies = & dumpbin.exe /DEPENDENTS $exe
    if ($LASTEXITCODE -ne 0) { throw "Cannot inspect imports in $exe" }
    $dependencies | Set-Content -Encoding utf8 (Join-Path $buildInfo "$name.dependencies.txt")
    $imports = @($dependencies | ForEach-Object {
        if ($_ -match '^\s*([^\s]+\.(?:dll|drv))\s*$') {
            $Matches[1].ToLowerInvariant()
        }
    } | Sort-Object -Unique)
    if ($imports.Count -eq 0) {
        throw "No imports were parsed for $name; refusing an unchecked static package."
    }
    $unexpected = @($imports | Where-Object {
        $isSystemLibrary = $systemLibraries -contains $_
        $isApiSet = $_ -match '^(?:api|ext)-ms-win-[a-z0-9-]+\.dll$'
        $isDynamicCrtApi = $_ -match '^api-ms-win-crt-'
        -not ($isSystemLibrary -or ($isApiSet -and -not $isDynamicCrtApi))
    })
    if ($unexpected.Count -ne 0) {
        throw "$name has unapproved DLL imports: $($unexpected -join ', '); refusing a static package."
    }
    $optional = @($imports | Where-Object { $_ -match '^ext-ms-win-' })
    if ($optional.Count -ne 0) {
        throw "$name imports optional API sets: $($optional -join ', ')"
    }
    $headers = & dumpbin.exe /HEADERS $exe
    if ($LASTEXITCODE -ne 0) { throw "Cannot inspect headers in $exe" }
    $subsystemVersion = ($headers | Select-String '([0-9.]+) subsystem version').Matches[0].Groups[1].Value
    $osVersion = ($headers | Select-String '([0-9.]+) operating system version').Matches[0].Groups[1].Value
    if ($subsystemVersion -ne '10.00' -or [version]$osVersion -gt [version]'10.0') {
        throw "$name PE header declares OS $osVersion / subsystem $subsystemVersion; Windows 10 needs 10.00"
    }
    Copy-Item -LiteralPath $exe -Destination $out
}
Copy-Item -LiteralPath (Join-Path $root 'COPYING') -Destination $out
Copy-Item -LiteralPath (Join-Path $notices 'ACKNOWLEDGMENTS') -Destination $out
$revision = & git.exe -C $VcpkgRoot rev-parse HEAD
if ($LASTEXITCODE -eq 0) { $revision | Set-Content (Join-Path $buildInfo 'vcpkg-revision.txt') }
$licenses = Join-Path $buildInfo 'licenses'
New-Item -ItemType Directory -Force -Path $licenses | Out-Null
Get-ChildItem (Join-Path $build "vcpkg_installed/$triplet/share") -Filter copyright -Recurse |
    ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $licenses ($_.Directory.Name + '.txt')) }
$distribution = Join-Path $root 'dist'
New-Item -ItemType Directory -Force -Path $distribution | Out-Null
$archive = Join-Path $distribution "dewarper-$artifactVersion-windows-amd64-portable.zip"
$payload = @($executables + 'COPYING' + 'ACKNOWLEDGMENTS') | ForEach-Object { Join-Path $out $_ }
Compress-Archive -LiteralPath $payload -DestinationPath $archive -Force
$digest = (Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash.ToLowerInvariant()
"$digest  $([IO.Path]::GetFileName($archive))" | Set-Content -Encoding ascii ($archive + '.sha256')
Write-Host "Packaged $archive"
Write-Host "Build reports and dependency notices remain in $buildInfo"
Write-Host 'Use a self-contained static ImageMagick SDK with zero-configuration support.'
Write-Host 'COPYING and ACKNOWLEDGMENTS are included in the ZIP.'
Write-Host 'Run all three programs on clean Windows 10 x64. This script does not certify runtime portability.'

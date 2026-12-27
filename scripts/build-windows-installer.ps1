param([Parameter(Mandatory=$true)][string]$Archive, [Parameter(Mandatory=$true)][string]$Output)
$ErrorActionPreference = 'Stop'
$sourceArchive = (Resolve-Path -LiteralPath $Archive).Path
$outputPath = [IO.Path]::GetFullPath($Output)
$builder = Join-Path $env:SystemRoot 'System32\iexpress.exe'
if (-not (Test-Path -LiteralPath $builder)) { throw 'Windows IExpress is required; use the portable ZIP on other operating systems.' }
# ASCII staging also works when the source project is in a non-Latin profile.
$staging = Join-Path $env:PUBLIC ('TaskMintInstallerBuild-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $staging | Out-Null
Copy-Item -LiteralPath $sourceArchive -Destination (Join-Path $staging 'TaskMint.zip')
$bootstrap = @'
@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $target=Join-Path $env:LOCALAPPDATA ('Programs\TaskMint-10.0-' + (Get-Date -Format yyyyMMdd-HHmmss)); New-Item -ItemType Directory -Path $target -Force | Out-Null; Expand-Archive -LiteralPath (Join-Path (Get-Location) 'TaskMint.zip') -DestinationPath $target; Set-Location -LiteralPath $target; & '.\Install TaskMint.cmd'"
if errorlevel 1 pause
'@
[IO.File]::WriteAllText((Join-Path $staging 'Install.cmd'), $bootstrap, [Text.Encoding]::ASCII)
$built = Join-Path $staging 'TaskMint-Setup.exe'
$sed = @"
[Version]
Class=IEXPRESS
SEDVersion=3
[Options]
PackagePurpose=InstallApp
ShowInstallProgramWindow=1
HideExtractAnimation=0
UseLongFileName=1
InsideCompressed=0
CAB_FixedSize=0
CAB_ResvCodeSigning=0
RebootMode=N
InstallPrompt=Install TaskMint locally in a new versioned folder? Existing data and installations are preserved. Python 3.11 and internet for dependencies are required.
DisplayLicense=
FinishMessage=TaskMint extracted. Start it from the new TaskMint folder in your local Programs directory. Models and training stay on your own computer.
TargetName=$built
FriendlyName=TaskMint 10 local CPU platform
AppLaunched=cmd.exe /c Install.cmd
PostInstallCmd=<None>
AdminQuietInstCmd=
UserQuietInstCmd=
SourceFiles=SourceFiles
[SourceFiles]
SourceFiles0=$staging\
[SourceFiles0]
%FILE0%=
%FILE1%=
[Strings]
FILE0="TaskMint.zip"
FILE1="Install.cmd"
"@
$sedPath = Join-Path $staging 'TaskMint.sed'
[IO.File]::WriteAllText($sedPath, $sed, [Text.Encoding]::ASCII)
$process = Start-Process -FilePath $builder -ArgumentList @('/N','/Q',$sedPath) -WindowStyle Hidden -PassThru -Wait
if ($process.ExitCode -ne 0 -or -not (Test-Path -LiteralPath $built)) { throw "IExpress build failed. Retained build inputs at $staging" }
Copy-Item -LiteralPath $built -Destination $outputPath
Get-FileHash -LiteralPath $outputPath -Algorithm SHA256
Write-Output "Build inputs retained at $staging. The installer was built but not executed."

<#
.SYNOPSIS
  Build SQLite on Windows with glcc and run its "veryquick" Tcl suite.

.DESCRIPTION
  The Windows counterpart of download-sqlite.sh. It builds a Tcl 8.6
  shell, generates SQLite's amalgamation, builds the testfixture harness
  with mingw-w64 gcc, recompiles sqlite3.c with glcc's native backend
  (the Win64 ABI is the Microsoft x64 one either way, but only the mingw
  target is supported), and runs test/veryquick.test.

  Requires both toolchains: an MSVC environment (nmake generates the
  amalgamation and builds Tcl; run from a Developer PowerShell, after
  ilammy/msvc-dev-cmd on CI) and mingw-w64 gcc on PATH (MSYS2's
  /mingw64/bin, which CI adds via setup-msys2).

  Environment:
    GLCC              path to glcc (default: target/release/glcc.exe,
                      falling back to target/debug/glcc.exe)
    SQLITE_WORKDIR    scratch/download dir (default: %TEMP%\glcc-sqlite)
    TCLSH_CMD         an existing tclsh86t.exe to reuse (skips the build)
    TCL_LIBRARY       Tcl script library matching TCLSH_CMD
#>
[CmdletBinding()]
param(
  [string]$Version = "3540100",
  [string]$Url = ""
)

$ErrorActionPreference = "Stop"

function Invoke-Checked {
  param([scriptblock]$Command, [string]$What)
  & $Command
  if ($LASTEXITCODE -ne 0) { throw "$What failed (exit $LASTEXITCODE)" }
}

function Import-MsvcEnvironment {
  if (Get-Command cl.exe -ErrorAction SilentlyContinue) { return }

  $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
  if (-not (Test-Path $vswhere)) {
    throw "cl.exe is not on PATH and vswhere.exe was not found; run from a Developer prompt"
  }
  $install = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
  if (-not $install) { throw "no MSVC installation found" }
  $vcvars = Join-Path $install "VC\Auxiliary\Build\vcvars64.bat"
  if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found at $vcvars" }

  foreach ($line in (cmd /c "`"$vcvars`" >nul 2>&1 && set")) {
    if ($line -match '^([^=]+)=(.*)$') {
      Set-Item -Path "Env:$($matches[1])" -Value $matches[2]
    }
  }
  if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    throw "failed to import the MSVC environment from $vcvars"
  }
}

# The harness compile line carries SQLite's own -D/-I set. Reusing it
# keeps the glcc build in step with the pinned source instead of copying
# a flag list that upstream can change.
function Get-TestfixtureLine {
  param([string]$Log)

  $line = Get-Content $Log | Where-Object { $_ -match 'sqlite3\.c' -and $_ -match '(^|\s)cl(\.exe)? ' } |
    Select-Object -First 1
  if (-not $line) { throw "could not find the testfixture compile line in $Log" }
  return $line.Trim()
}

function Get-GlccFlags {
  param([string]$Log)

  $flags = New-Object System.Collections.Generic.List[string]
  foreach ($token in ((Get-TestfixtureLine -Log $Log) -split '\s+')) {
    if ($token -like '-DSQLITE_PRIVATE=*') { $flags.Add("-DSQLITE_PRIVATE="); continue }
    if ($token -like '-D*' -or $token -like '-I*' -or $token -match '^-O[0-9sgz]?$') {
      $flags.Add(($token -replace '\\', '/'))
    }
    # Everything else is cl-only (-W4, -MT, -Zi, -wd*, -fp:*, -Fe*, /link)
    # or a source file; glcc does not understand those.
  }
  return $flags.ToArray()
}

function Get-TestfixtureBuild {
  param([string]$Log)

  $tokens = @((Get-TestfixtureLine -Log $Log) -split '\s+')
  $linkAt = [Array]::IndexOf($tokens, '/link')
  if ($linkAt -lt 2) { throw "could not find /link in the testfixture compile line" }

  # Skip the leading `cl` executable token; the caller invokes cl.exe.
  $pre = @($tokens[1..($linkAt - 1)])
  $sources = @($pre | Where-Object { $_ -match '\.(c|cc|cpp)$' })
  if ($sources.Count -eq 0) { throw "the testfixture compile line has no sources" }

  $compileFlags = @($pre | Where-Object {
    $_ -notmatch '\.(c|cc|cpp)$' -and $_ -notmatch '^-Fe' -and $_ -notmatch '^-Fo'
  } | ForEach-Object {
    if ($_ -like '-DSQLITE_PRIVATE=*') { '-DSQLITE_PRIVATE=' } else { $_ }
  })

  $linkArgs = @($tokens[$linkAt..($tokens.Count - 1)])
  return [pscustomobject]@{
    Sources       = $sources
    CompileFlags  = $compileFlags
    LinkArgs      = $linkArgs
  }
}

# The harness line is an MSVC command. Keep the preprocessor, include,
# and optimization tokens; drop the ones gcc spells differently or that
# would swallow the next argument (-MT, -Zi, -W4, -fp:precise, ...).
function Get-GccFlags {
  param([string[]]$Tokens)

  return @($Tokens | Where-Object {
    $_ -like '-D*' -or $_ -like '-I*' -or $_ -match '^-O[d0-9sgz]?$'
  } | ForEach-Object {
    if ($_ -eq '-Od') { '-O0' }
    elseif ($_ -eq '-Ox') { '-O2' }
    elseif ($_ -like '-I*') { $_ -replace '\\', '/' }
    else { $_ }
  })
}

$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$glcc = if ($env:GLCC) { $env:GLCC }
        elseif (Test-Path (Join-Path $repo "target\release\glcc.exe")) { Join-Path $repo "target\release\glcc.exe" }
        else { Join-Path $repo "target\debug\glcc.exe" }
if (-not (Test-Path $glcc)) { throw "glcc not found at $glcc (run 'cargo build' or set GLCC=...)" }

$work = if ($env:SQLITE_WORKDIR) { $env:SQLITE_WORKDIR } else {
  Join-Path ([System.IO.Path]::GetTempPath()) "glcc-sqlite"
}
New-Item -ItemType Directory -Force -Path $work | Out-Null

if (-not $Url) { $Url = "https://sqlite.org/2026/sqlite-src-$Version.zip" }
$src = Join-Path $work "sqlite-src-$Version"

Import-MsvcEnvironment

# --- Tcl 8.6 -------------------------------------------------------------
# SQLite's suite does not work with Tcl 9 (its regexp expectations start
# with '-'), and the Windows runner ships no Tcl at all.
$tclsh = $env:TCLSH_CMD
if (-not $tclsh) {
  $tclTag = "core-8-6-16"
  $tclRoot = Join-Path $work "tcl-$tclTag"
  $tclsh = Get-ChildItem $tclRoot -Recurse -Filter "tclsh86t.exe" -ErrorAction SilentlyContinue |
    Select-Object -First 1 -ExpandProperty FullName

  if (-not $tclsh) {
    $tgz = Join-Path $work "$tclTag.tar.gz"
    if (-not (Test-Path $tclRoot)) {
      Write-Host "Downloading Tcl $tclTag"
      Invoke-WebRequest -UseBasicParsing "https://github.com/tcltk/tcl/archive/refs/tags/$tclTag.tar.gz" -OutFile $tgz
      Invoke-Checked { tar -xzf $tgz -C $work } "extracting Tcl"
    }
    # win/makefile.vc stamps tclUuid.h from manifest.uuid via `git rev-parse`;
    # a fixed uuid keeps the tarball build hermetic and git-free.
    $uuid = Join-Path $tclRoot "manifest.uuid"
    if (-not (Test-Path $uuid)) {
      Set-Content -Path $uuid -Value "git-0000000000000000000000000000000000000000"
    }
    Write-Host "Building Tcl $tclTag"
    Push-Location (Join-Path $tclRoot "win")
    try { Invoke-Checked { nmake -nologo -f makefile.vc release } "building Tcl" }
    finally { Pop-Location }

    $tclsh = Get-ChildItem $tclRoot -Recurse -Filter "tclsh86t.exe" |
      Select-Object -First 1 -ExpandProperty FullName
    if (-not $tclsh) { throw "the Tcl build produced no tclsh86t.exe" }
  }
}

$tclBin = Split-Path $tclsh -Parent
$tclRoot = Split-Path (Split-Path $tclBin -Parent) -Parent
$tclLibrary = if ($env:TCL_LIBRARY) { $env:TCL_LIBRARY } else { Join-Path $tclRoot "library" }
if (-not (Test-Path $tclLibrary)) { throw "Tcl script library not found at $tclLibrary" }

# --- SQLite source -------------------------------------------------------
if (-not (Test-Path (Join-Path $src "Makefile.msc"))) {
  $zip = Join-Path $work "sqlite-src-$Version.zip"
  Write-Host "Downloading $Url"
  Invoke-WebRequest -UseBasicParsing $Url -OutFile $zip
  Invoke-Checked { Expand-Archive -Path $zip -DestinationPath $work -Force } "extracting SQLite"
}

# nmake macros for a Tcl-enabled testfixture.
$env:TCLVERSION = "86"
$env:TCLSUFFIX = "t"
$env:TCLINCDIR = Join-Path $tclRoot "generic"
$env:TCLLIBDIR = $tclBin
$env:LIBTCL = "tcl86t.lib"
$env:LIBTCLPATH = $tclBin
$env:TCLSH_CMD = $tclsh
$env:TCL_LIBRARY = $tclLibrary
$env:PATH = "$tclBin;$env:PATH"

Push-Location $src
try {
  Write-Host "Generating the SQLite amalgamation"
  Invoke-Checked { nmake -nologo -f Makefile.msc sqlite3.c } "generating sqlite3.c"

  # A dry run of the harness build prints the compile invocation (sources
  # and flags) without compiling anything. USE_SEH=0 makes the Makefile
  # pass -DSQLITE_OMIT_SEH=1 to every translation unit, so the mingw-built
  # harness and the glcc-compiled sqlite3.c agree on struct layouts.
  $dryRun = Join-Path $work "testfixture-cl.txt"
  Invoke-Checked { nmake -nologo -n -f Makefile.msc testfixture.exe USE_SEH=0 *> $dryRun } "collecting compile flags"
  $flags = Get-GlccFlags -Log $dryRun
  $build = Get-TestfixtureBuild -Log $dryRun

  # The dry run lists tclsqlite-ex.c but does not generate it; the real
  # makefile rule combines qrf.c and tclsqlite.c into that file.
  Write-Host "Generating tclsqlite-ex.c"
  Invoke-Checked {
    & $tclsh tool\mkcombo.tcl ext\qrf\qrf.h ext\qrf\qrf.c src\tclsqlite.c -o tclsqlite-ex.c
  } "generating tclsqlite-ex.c"

  $gcc = "x86_64-w64-mingw32-gcc"
  if (-not (Get-Command $gcc -ErrorAction SilentlyContinue)) {
    throw "$gcc is not on PATH (install MSYS2's mingw-w64-x86_64-gcc)"
  }
  $compileFlags = @(Get-GccFlags $build.CompileFlags)

  # mingw's winnt.h pulls in <x86intrin.h>, whose inline wrappers use
  # __builtin_ia32_* operations glcc does not implement. The suite needs
  # no intrinsics, so suppress the include and SQLite's own intrinsic use.
  $flags += '-D_X86INTRIN_H_INCLUDED', '-DSQLITE_DISABLE_INTRINSIC'
  Write-Host "Compiling sqlite3.c with $glcc (native backend, mingw target)"
  $sw = [Diagnostics.Stopwatch]::StartNew()
  Invoke-Checked {
    & $glcc --target=x86_64-pc-windows-gnu -fbackend=native @flags sqlite3.c -c -o sqlite3-glcc.obj
  } "compiling sqlite3.c with glcc"
  Write-Host ("glcc compiled sqlite3.c in {0:n0}s" -f $sw.Elapsed.TotalSeconds)

  # Compile the harness one source at a time instead of in one process.
  # This keeps memory bounded on hosted runners and gives a useful
  # diagnostic if one test source fails.
  $objects = New-Object System.Collections.Generic.List[string]
  $seen = @{}
  foreach ($source in $build.Sources) {
    $base = [IO.Path]::GetFileNameWithoutExtension($source)
    if ($base -eq "sqlite3") { continue }
    $object = "$base.obj"
    if ($seen.ContainsKey($object)) { throw "duplicate object name $object for $source" }
    $seen[$object] = $true
    Write-Host "  gcc $source"
    $sourceArg = $source -replace '\\', '/'
    Invoke-Checked {
      & $gcc -c @compileFlags $sourceArg -o $object
    } "compiling $source"
    $objects.Add($object)
  }
  if (-not (Test-Path sqlite3-glcc.obj)) { throw "glcc did not produce sqlite3-glcc.obj" }
  $objects.Add("sqlite3-glcc.obj")

  Remove-Item testfixture.exe -ErrorAction SilentlyContinue
  Write-Host "Linking testfixture against the glcc object"
  # Tcl stays MSVC-built: the harness only talks to its DLL through the
  # public API, so the CRT behind the DLL boundary does not matter. ld
  # links a DLL directly, generating the import table itself.
  $tclDll = Join-Path $tclBin "tcl86t.dll"
  if (-not (Test-Path $tclDll)) { throw "Tcl DLL not found at $tclDll" }
  $tclDllArg = $tclDll -replace '\\', '/'
  $objectArgs = @($objects)
  Invoke-Checked {
    & $gcc -o testfixture.exe @objectArgs $tclDllArg -lws2_32 -luser32 -ladvapi32
  } "linking testfixture"

  Remove-Item -Recurse -Force testdir -ErrorAction SilentlyContinue
  $log = Join-Path $work "veryquick.log"
  Write-Host "Running the veryquick suite"
  & .\testfixture.exe test\veryquick.test *> $log
  $code = $LASTEXITCODE

  $summary = Select-String -Path $log -Pattern '^(\d+) errors out of (\d+) tests' | Select-Object -Last 1
  if ($code -eq 0 -and $summary -and $summary.Matches[0].Groups[1].Value -eq "0") {
    Write-Host $summary.Line.Trim()
    Write-Host "SQLite veryquick suite passed."
    exit 0
  }

  Write-Host "SQLite veryquick suite FAILED (exit $code):" -ForegroundColor Red
  if ($summary) { Write-Host $summary.Line.Trim() }
  Select-String -Path $log -Pattern '^! ' | Select-Object -First 40 | ForEach-Object { $_.Line.Trim() }
  if (-not $summary) {
    Write-Host "No result summary; last lines of ${log}:"
    Get-Content $log | Select-Object -Last 20
  }
  exit 1
}
finally {
  Pop-Location
}

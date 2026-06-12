param(
    [Parameter(Mandatory = $true)]
    [string]$Port,

    [string]$Fqbn = "esp8266:esp8266:nodemcuv2"
)

$ErrorActionPreference = "Stop"
$SketchDir = Join-Path $PSScriptRoot "face_tracker_servo"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
$SketchFile = Join-Path $SketchDir "face_tracker_servo.ino"

function Resolve-ArduinoCli {
    if (Get-Command arduino-cli -ErrorAction SilentlyContinue) {
        return (Get-Command arduino-cli).Source
    }

    $candidates = @(
        (Join-Path $RepoRoot "tools\arduino-cli\arduino-cli.exe"),
        "$env:LOCALAPPDATA\Arduino CLI\arduino-cli.exe",
        "$env:ProgramFiles\Arduino CLI\arduino-cli.exe"
    )

    foreach ($path in $candidates) {
        if (Test-Path $path) {
            return $path
        }
    }

    return $null
}

$arduinoCli = Resolve-ArduinoCli
if (-not $arduinoCli) {
    Write-Host ""
    Write-Host "ERROR: arduino-cli was not found." -ForegroundColor Red
    Write-Host ""
    Write-Host "Your COM port ($Port) is fine — the upload script never reached the board"
    Write-Host "because the Arduino CLI tool is not installed."
    Write-Host ""
    Write-Host "Option A — Install arduino-cli (command line):"
    Write-Host "  1. Download: https://downloads.arduino.cc/arduino-cli/arduino-cli_latest_Windows_64bit.zip"
    Write-Host "  2. Extract arduino-cli.exe to: $RepoRoot\tools\arduino-cli\"
    Write-Host "  3. Run setup once:"
    Write-Host "     tools\arduino-cli\arduino-cli.exe config init"
    Write-Host "     tools\arduino-cli\arduino-cli.exe core update-index"
    Write-Host "     tools\arduino-cli\arduino-cli.exe core install esp8266:esp8266"
    Write-Host "     tools\arduino-cli\arduino-cli.exe lib install PubSubClient"
    Write-Host "  4. Re-run this script with -Port $Port"
    Write-Host ""
    Write-Host "Option B — Use Arduino IDE (easier if already installed):"
    Write-Host "  1. Open: $SketchFile"
    Write-Host "  2. Board: ESP8266 -> NodeMCU 1.0 (ESP-12E Module)"
    Write-Host "  3. Port: $Port"
    Write-Host "  4. Click Upload"
    Write-Host ""
    throw "arduino-cli not found"
}

Write-Host "Using arduino-cli: $arduinoCli"
Write-Host "Compiling $SketchDir for $Fqbn"
& $arduinoCli compile --fqbn $Fqbn $SketchDir

Write-Host "Uploading to port $Port"
& $arduinoCli upload -p $Port --fqbn $Fqbn $SketchDir

Write-Host "Done. Open Serial Monitor at 115200 baud."

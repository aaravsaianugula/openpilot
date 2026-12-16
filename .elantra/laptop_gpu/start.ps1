# Run at logon / network-connect by the LaptopGpu task (setup.ps1), elevated: refresh the code, watch the comma link, keep the server up.
# -Local <repo root> copies the files from there instead of GitHub (deploy before pushing).
param([string]$Branch = "master", [switch]$Prepare, [string]$Local)
$root = "$env:ProgramData\laptop_gpu"
$python = "$root\venv\Scripts\python.exe"
# that python.exe is only a launcher that starts this one as a second process; run it directly as the venv,
# one process (High priority)
$base = "$env:ProgramFiles\Python312\python.exe"
$server = "$root\repo\.elantra\laptop_gpu\server.py"
$nvdrs = "$root\repo\.elantra\laptop_gpu\nvdrs.py"
$saved = "$root\power_saved.json"

# the branch's latest server and protocol, all or nothing; offline keeps what is here
$files = ".elantra/laptop_gpu/server.py", ".elantra/laptop_gpu/nvdrs.py", ".elantra/laptop_gpu/status.ps1", ".elantra/laptop_gpu/link_bench.py",".elantra/fetch_lfs_object.py", ".elantra/laptop_gpu/winusb.py", "openpilot/selfdrive/modeld/laptop.py"
try {
  foreach ($f in $files) {
    New-Item -ItemType Directory -Force (Split-Path "$root\new\$f") | Out-Null
    if ($Local) { Copy-Item "$Local\$f" "$root\new\$f" -Force }
    else { Invoke-WebRequest "https://raw.githubusercontent.com/aaravsaianugula/openpilot/$Branch/$f" -OutFile "$root\new\$f" -TimeoutSec 20 }
  }
  Copy-Item "$root\new\*" "$root\repo" -Recurse -Force
} catch { "code update skipped: $_" }

if ($Prepare) { & $python $server --prepare; exit $LASTEXITCODE }

# the Windows power overlay (Best performance / Balanced slider) has no powercfg switch: powrprof.dll; keep-awake is kernel32
Add-Type -Name P -Namespace LG -MemberDefinition @'
[DllImport("powrprof.dll")] public static extern uint PowerGetActualOverlayScheme(out Guid g);
[DllImport("powrprof.dll")] public static extern uint PowerSetActiveOverlayScheme(ref Guid g);
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);
'@
$bestPerf = [guid]"ded574b5-45a0-4f42-8737-46345c09c238"  # Balanced is 00000000-0000-0000-0000-000000000000

function Get-Pwr($sub, $name, $kind) {  # AC or DC index of a power setting in the active scheme (/qh: lid action is hidden), or $null when this machine lacks it
  $m = powercfg /qh SCHEME_CURRENT $sub $name | Select-String "Current $kind Power Setting Index: 0x([0-9a-f]+)"
  if ($m) { [Convert]::ToInt32($m.Matches[0].Groups[1].Value, 16) }
}
function Set-Pwr($sub, $name, $kind, $v) {
  if ($v -is [int] -or $v -is [long]) {
    $cmd = if ($kind -eq "DC") { "/setdcvalueindex" } else { "/setacvalueindex" }
    powercfg $cmd SCHEME_CURRENT $sub $name $v
  }
}

function Enter-Linked {
  if (-not (Test-Path $saved)) {  # a crash mid-link must not overwrite the originals with the linked values
    $g = [guid]::Empty; [void][LG.P]::PowerGetActualOverlayScheme([ref]$g)
    @{ lid = Get-Pwr SUB_BUTTONS LIDACTION AC; lid_dc = Get-Pwr SUB_BUTTONS LIDACTION DC
       standby = Get-Pwr SUB_SLEEP STANDBYIDLE AC; standby_dc = Get-Pwr SUB_SLEEP STANDBYIDLE DC
       hibernate = Get-Pwr SUB_SLEEP HIBERNATEIDLE AC; hibernate_dc = Get-Pwr SUB_SLEEP HIBERNATEIDLE DC
       video = Get-Pwr SUB_VIDEO VIDEOIDLE AC; video_dc = Get-Pwr SUB_VIDEO VIDEOIDLE DC
       boost = Get-Pwr SUB_PROCESSOR PERFBOOSTMODE AC; boost_dc = Get-Pwr SUB_PROCESSOR PERFBOOSTMODE DC
       overlay = "$g" } | ConvertTo-Json | Set-Content $saved
  }
  foreach ($k in "AC", "DC") {
    Set-Pwr SUB_BUTTONS LIDACTION $k 0; Set-Pwr SUB_SLEEP STANDBYIDLE $k 0; Set-Pwr SUB_SLEEP HIBERNATEIDLE $k 0
    # Display timeout triggers Modern Standby (S0ix) even with ES_SYSTEM_REQUIRED; disable while linked (lid still blanks backlight)
    Set-Pwr SUB_VIDEO VIDEOIDLE $k 0
    # CPU boost off: CPU boost + GPU + battery charging overdraw the supply and the EC throttles the whole CPU to ~400 MHz for
    # seconds (PROCHOT), which starves the GPU (75-500 ms frames); the CPU only feeds the GPU, base clock is plenty
    Set-Pwr SUB_PROCESSOR PERFBOOSTMODE $k 0
  }
  powercfg /setactive SCHEME_CURRENT
  [void][LG.P]::PowerSetActiveOverlayScheme([ref]$bestPerf)
  & $python $nvdrs apply
}
function Exit-Linked {
  [void][LG.P]::SetThreadExecutionState([uint32]2147483648)  # ES_CONTINUOUS alone: drop the keep-awake
  if (Test-Path $saved) {
    $s = Get-Content $saved -Raw | ConvertFrom-Json
    Set-Pwr SUB_BUTTONS LIDACTION AC $s.lid; Set-Pwr SUB_BUTTONS LIDACTION DC $s.lid_dc
    Set-Pwr SUB_SLEEP STANDBYIDLE AC $s.standby; Set-Pwr SUB_SLEEP STANDBYIDLE DC $s.standby_dc
    Set-Pwr SUB_SLEEP HIBERNATEIDLE AC $s.hibernate; Set-Pwr SUB_SLEEP HIBERNATEIDLE DC $s.hibernate_dc
    Set-Pwr SUB_VIDEO VIDEOIDLE AC $s.video; Set-Pwr SUB_VIDEO VIDEOIDLE DC $s.video_dc
    Set-Pwr SUB_PROCESSOR PERFBOOSTMODE AC $s.boost; Set-Pwr SUB_PROCESSOR PERFBOOSTMODE DC $s.boost_dc
    powercfg /setactive SCHEME_CURRENT
    $g = [guid]$s.overlay; [void][LG.P]::PowerSetActiveOverlayScheme([ref]$g)
    Remove-Item $saved
  }
  & $python $nvdrs restore
}
# the comma's aux gadget (laptop.py): a WinUSB device by its MS OS compat ID; the server opens it by this interface GUID
$guid = "{82cbba0c-55a3-4913-b292-6e4f6ac35408}"
function Get-Link { Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue | Where-Object { $_.InstanceId -like 'USB\VID_1D6B&PID_0105\*' -and $_.Status -eq 'OK' } | Select-Object -First 1 }
function Set-LinkGuid($d) {  # the gadget sends it as an MS OS property too; this makes sure WinUSB registers it
  $k = "HKLM:\SYSTEM\CurrentControlSet\Enum\$($d.InstanceId)\Device Parameters"
  $registered = Get-ChildItem "HKLM:\SYSTEM\CurrentControlSet\Control\DeviceClasses\$guid" -ErrorAction SilentlyContinue | Where-Object PSChildName -like '*VID_1D6B&PID_0105*'
  if ((Test-Path $k) -and -not $registered -and -not (@((Get-ItemProperty $k -ErrorAction SilentlyContinue).DeviceInterfaceGUIDs) -contains $guid)) {
    New-ItemProperty $k -Name DeviceInterfaceGUIDs -PropertyType MultiString -Value @($guid) -Force | Out-Null
    pnputil /restart-device "$($d.InstanceId)" | Out-Null
  }
}

if ((Test-Path $saved) -and -not (Get-Link)) { Exit-Linked }  # recover from a crash or reboot while linked

$proc = $null
$linked = $false
while ($true) {
  $a = Get-Link
  if ($a) {
    Set-LinkGuid $a
    if (-not $linked) { Enter-Linked; $linked = $true }
    [void][LG.P]::SetThreadExecutionState([uint32]2147483651)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED (blocks S0ix Modern Standby)
  } elseif ($linked) { Exit-Linked; $linked = $false }
  if ($null -eq $proc -or $proc.HasExited) {
    foreach ($f in "log", "err") { Move-Item "$root\server.$f" "$root\server.prev.$f" -Force -ErrorAction SilentlyContinue }  # keep the crashed run's log
    $env:__PYVENV_LAUNCHER__ = $python  # what the launcher itself passes: the venv's prefix and site-packages
    $proc = Start-Process $base -ArgumentList "`"$server`"" -NoNewWindow -PassThru -RedirectStandardOutput "$root\server.log" -RedirectStandardError "$root\server.err"
  }
  Start-Sleep 5
}

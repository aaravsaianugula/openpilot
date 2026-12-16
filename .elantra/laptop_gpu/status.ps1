# Laptop GPU state, for debugging over ssh (home WiFi: the cable carries no IP):
#   powershell -NoProfile -ExecutionPolicy Bypass -File C:\ProgramData\laptop_gpu\repo\.elantra\laptop_gpu\status.ps1 [-Log 40]
param([int]$Log = 25)
$root = "$env:ProgramData\laptop_gpu"
"== link (comma aux port: USB bulk, WinUSB)"
$d = Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue | Where-Object InstanceId -like 'USB\VID_1D6B&PID_0105\*'
if (-not $d) { "no comma gadget (VID_1D6B&PID_0105): comma not plugged in, or its aux gadget is down" }
foreach ($n in $d) {
  "{0} '{1}' status={2} class={3} service={4}" -f $n.InstanceId, $n.FriendlyName, $n.Status, $n.Class, (Get-PnpDeviceProperty -InstanceId $n.InstanceId DEVPKEY_Device_Service -ErrorAction SilentlyContinue).Data
  "  DeviceInterfaceGUIDs: $((Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Enum\$($n.InstanceId)\Device Parameters" -ErrorAction SilentlyContinue).DeviceInterfaceGUIDs)"
}
"== server"
Get-CimInstance Win32_Process -Filter "Name='python.exe' or Name='powershell.exe'" | Where-Object CommandLine -match 'laptop_gpu' | ForEach-Object {
  $p = Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue
  "{0} prio={1} started={2} {3}" -f $_.ProcessId, $p.PriorityClass, $p.StartTime, $_.CommandLine
}
Get-NetTCPConnection -LocalPort 8390 -ErrorAction SilentlyContinue | ForEach-Object { "8390 {0} {1}:{2} pid={3} {4}" -f $_.State, $_.RemoteAddress, $_.RemotePort, $_.OwningProcess, (Get-Process -Id $_.OwningProcess).Path }
$i = Get-ScheduledTaskInfo LaptopGpu -ErrorAction SilentlyContinue
"task: $((Get-ScheduledTask LaptopGpu -ErrorAction SilentlyContinue).State), last run $($i.LastRunTime), result $($i.LastTaskResult)"
"== firewall (unused by the USB link)"
Get-NetFirewallRule -Name LaptopGpu, LaptopGpuSsh -ErrorAction SilentlyContinue | ForEach-Object {
  "{0} enabled={1} port={2} remote={3} if={4} {5}" -f $_.Name, $_.Enabled, ($_ | Get-NetFirewallPortFilter).LocalPort, ($_ | Get-NetFirewallAddressFilter).RemoteAddress, ($_ | Get-NetFirewallInterfaceFilter).InterfaceAlias, ($_ | Get-NetFirewallApplicationFilter).Program
}
"== power"
Add-Type -Name S -Namespace LGS -MemberDefinition '[DllImport("powrprof.dll")] public static extern uint PowerGetActualOverlayScheme(out Guid g);'
$g = [guid]::Empty; [void][LGS.S]::PowerGetActualOverlayScheme([ref]$g)
"linked power settings applied: $(Test-Path "$root\power_saved.json"), overlay $g (ded574b5-... = Best performance)"
foreach ($p in @("SUB_BUTTONS LIDACTION", "SUB_SLEEP STANDBYIDLE", "SUB_VIDEO VIDEOIDLE", "SUB_PROCESSOR PERFBOOSTMODE")) {
  $sub, $name = $p -split ' '
  $vals = (powercfg /qh SCHEME_CURRENT $sub $name | Select-String "Current (AC|DC) Power Setting Index: 0x[0-9a-f]+" | ForEach-Object { $_.Line.Trim() }) -join '; '
  "$name`: $vals"
}
"== gpu"
nvidia-smi --query-gpu=name,pstate,utilization.gpu,power.draw,power.limit,clocks.sm,temperature.gpu,memory.used,memory.total --format=csv,noheader
"== models (gate passed)"
Get-ChildItem "$root\repo\.git\lfs\objects" -Recurse -Filter *.ok -ErrorAction SilentlyContinue | ForEach-Object { (Get-Content $_.FullName -Raw) -replace '\s+', ' ' }
foreach ($f in "server.log", "server.err", "server.prev.log", "server.prev.err") {
  if (Test-Path "$root\$f") { "== $f ($((Get-Item "$root\$f").LastWriteTime))"; Get-Content "$root\$f" -Tail $Log }
}

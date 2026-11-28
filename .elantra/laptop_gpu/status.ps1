# Laptop GPU state, for debugging over ssh (also through the comma: ssh -J comma@<comma> KREuclid@192.168.250.2):
#   powershell -NoProfile -ExecutionPolicy Bypass -File C:\ProgramData\laptop_gpu\repo\.elantra\laptop_gpu\status.ps1 [-Log 40]
param([int]$Log = 25)
$root = "$env:ProgramData\laptop_gpu"
"== link (comma aux port)"
$a = Get-NetAdapter -ErrorAction SilentlyContinue | Where-Object InterfaceDescription -match 'NCM'
if (-not $a) { "no NCM adapter: comma not plugged in, or its aux gadget is down" }
foreach ($n in $a) {
  "{0} '{1}' {2} {3} {4}" -f $n.InterfaceDescription, $n.Name, $n.Status, $n.LinkSpeed, (Get-NetConnectionProfile -InterfaceIndex $n.ifIndex -ErrorAction SilentlyContinue).NetworkCategory
  Get-NetIPAddress -InterfaceIndex $n.ifIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue | ForEach-Object { "  ip $($_.IPAddress)/$($_.PrefixLength)" }
}
if ($a | Where-Object Status -eq Up) {
  $r = Test-Connection 192.168.250.1 -Count 5 -ErrorAction SilentlyContinue
  "ping comma: $(@($r).Count)/5 replies, ms: $(($r | ForEach-Object ResponseTime) -join ' ')"
}
"== server"
Get-CimInstance Win32_Process -Filter "Name='python.exe' or Name='powershell.exe'" | Where-Object CommandLine -match 'laptop_gpu' | ForEach-Object {
  $p = Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue
  "{0} prio={1} started={2} {3}" -f $_.ProcessId, $p.PriorityClass, $p.StartTime, $_.CommandLine
}
Get-NetTCPConnection -LocalPort 8390 -ErrorAction SilentlyContinue | ForEach-Object { "8390 {0} {1}:{2} pid={3} {4}" -f $_.State, $_.RemoteAddress, $_.RemotePort, $_.OwningProcess, (Get-Process -Id $_.OwningProcess).Path }
$i = Get-ScheduledTaskInfo LaptopGpu -ErrorAction SilentlyContinue
"task: $((Get-ScheduledTask LaptopGpu -ErrorAction SilentlyContinue).State), last run $($i.LastRunTime), result $($i.LastTaskResult)"
"== firewall"
Get-NetFirewallRule -Name LaptopGpu, LaptopGpuSsh -ErrorAction SilentlyContinue | ForEach-Object {
  "{0} enabled={1} port={2} remote={3} if={4} {5}" -f $_.Name, $_.Enabled, ($_ | Get-NetFirewallPortFilter).LocalPort, ($_ | Get-NetFirewallAddressFilter).RemoteAddress, ($_ | Get-NetFirewallInterfaceFilter).InterfaceAlias, ($_ | Get-NetFirewallApplicationFilter).Program
}
"== power"
Add-Type -Name S -Namespace LGS -MemberDefinition '[DllImport("powrprof.dll")] public static extern uint PowerGetActualOverlayScheme(out Guid g);'
$g = [guid]::Empty; [void][LGS.S]::PowerGetActualOverlayScheme([ref]$g)
"linked power settings applied: $(Test-Path "$root\power_saved.json"), overlay $g (ded574b5-... = Best performance)"
powercfg /qh SCHEME_CURRENT SUB_BUTTONS LIDACTION | Select-String "Current AC Power Setting Index"
"== gpu"
nvidia-smi --query-gpu=name,pstate,utilization.gpu,power.draw,power.limit,clocks.sm,temperature.gpu,memory.used,memory.total --format=csv,noheader
"== models (gate passed)"
Get-ChildItem "$root\repo\.git\lfs\objects" -Recurse -Filter *.ok -ErrorAction SilentlyContinue | ForEach-Object { (Get-Content $_.FullName -Raw) -replace '\s+', ' ' }
foreach ($f in "server.log", "server.err", "server.prev.log", "server.prev.err") {
  if (Test-Path "$root\$f") { "== $f ($((Get-Item "$root\$f").LastWriteTime))"; Get-Content "$root\$f" -Tail $Log }
}

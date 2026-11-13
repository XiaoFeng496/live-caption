param([string]$Tag = "", [string]$Log = "D:\live-caption\_tmp\mem_matrix.txt")

$os    = Get-CimInstance Win32_OperatingSystem
$total = $os.TotalVisibleMemorySize / 1MB
$free  = $os.FreePhysicalMemory / 1MB
$used  = $total - $free
$pct   = 100 * $used / $total

$c = Get-Counter '\Memory\Committed Bytes','\Memory\Standby Cache Normal Priority Bytes','\Memory\Modified Page List Bytes' -ErrorAction SilentlyContinue
$d = @{}
foreach ($s in $c.CounterSamples) { $d[$s.Path.Split('\')[-1]] = $s.CookedValue / 1GB }

$n = 0; $ws = 0.0
Get-Process llama-server -ErrorAction SilentlyContinue | ForEach-Object { $n++; $ws += $_.WorkingSet64 }
$wsMB = [math]::Round($ws / 1MB)

$pw = (Get-Counter '\Process(llama-server*)\Working Set - Private' -ErrorAction SilentlyContinue).CounterSamples |
      Measure-Object CookedValue -Sum
$pwMB = if ($pw.Sum) { [math]::Round($pw.Sum / 1MB) } else { 0 }

$vram = [int]((nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -join '')
$gs   = (Get-Counter '\GPU Adapter Memory(*)\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples |
        Measure-Object CookedValue -Sum
$gsMB = [math]::Round($gs.Sum / 1MB)

$row = "{0,-14} | RAM {1,4:N1}/{2,4:N1}G {3,4:N1}% | commit {4,4:N1}G | standby {5,4:N1}G | llama x{6} WS {7,5}M priv {8,4}M | VRAM {9,5}M | gpuShared {10,4}M" -f `
    $Tag, $used, $total, $pct, $d['committed bytes'], $d['standby cache normal priority bytes'], $n, $wsMB, $pwMB, $vram, $gsMB

$row | Tee-Object -FilePath $Log -Append

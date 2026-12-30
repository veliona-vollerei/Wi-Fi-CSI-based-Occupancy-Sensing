$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$outDir = Join-Path $repoRoot 'analysis\live_demo'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$rules = @(
    @{ Name = 'WiFi-CSI-UDP-5005'; Display = 'Wi-Fi CSI ESP32 UDP 5005 (LocalSubnet)'; Proto = 'UDP'; Port = 5005 },
    @{ Name = 'WiFi-CSI-Demo-LAN-5174'; Display = 'Wi-Fi CSI Web 3D Vite 5174 (LocalSubnet)'; Proto = 'TCP'; Port = 5174 },
    @{ Name = 'WiFi-CSI-Demo-LAN-8765'; Display = 'Wi-Fi CSI Web 3D Bridge 8765 (LocalSubnet)'; Proto = 'TCP'; Port = 8765 }
)

foreach ($r in $rules) {
    if (Get-NetFirewallRule -Name $r.Name -ErrorAction SilentlyContinue) {
        Remove-NetFirewallRule -Name $r.Name
    }
    New-NetFirewallRule -Name $r.Name -DisplayName $r.Display -Direction Inbound -Action Allow -Protocol $r.Proto -LocalPort $r.Port -RemoteAddress LocalSubnet -Profile Any | Out-Null
    Write-Host "[OK] Opened Windows Firewall: $($r.Proto) $($r.Port) (LocalSubnet)"
}

'PASS' | Set-Content (Join-Path $outDir 'lan_firewall_status.txt') -Encoding UTF8
Write-Host "[DONE] Firewall configured for ESP32-S3 CSI UDP 5005 and 3D Web UI!"

$ErrorActionPreference='Stop'
$nic=Get-NetAdapter -Name 'Wi-Fi'
$ruleName='WiFi-CSI-Demo-LAN-5174'
if (Get-NetFirewallRule -Name $ruleName -ErrorAction SilentlyContinue) {
 Remove-NetFirewallRule -Name $ruleName
}
New-NetFirewallRule -Name $ruleName -DisplayName 'Wi-Fi CSI demo - local Wi-Fi only' -Direction Inbound -Action Allow -Protocol TCP -LocalPort 5174 -RemoteAddress LocalSubnet -InterfaceAlias $nic.Name -Profile Any | Out-Null
'PASS' | Set-Content 'D:\wifi_presence_dataset\analysis\live_demo\lan_firewall_status.txt'

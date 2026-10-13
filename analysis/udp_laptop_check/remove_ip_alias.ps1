# Run as Administrator only when the temporary CSI alias is no longer needed.
$ErrorActionPreference='Stop'
$nic=Get-NetAdapter -InterfaceIndex 9
if($nic.Name -ne 'Wi-Fi' -or $nic.InterfaceDescription -ne 'MediaTek Wi-Fi 6 MT7921 Wireless LAN Card'){throw 'Interface identity changed'}
if(Get-NetIPAddress -InterfaceIndex 9 -IPAddress 192.168.1.89 -ErrorAction SilentlyContinue){
 Remove-NetIPAddress -InterfaceIndex 9 -IPAddress 192.168.1.89 -Confirm:$false
}
netsh interface ipv4 set interface interface=9 dhcpstaticipcoexistence=disabled store=active
if($LASTEXITCODE -ne 0){throw 'Cannot restore coexistence setting'}
Get-NetIPAddress -InterfaceIndex 9 -AddressFamily IPv4

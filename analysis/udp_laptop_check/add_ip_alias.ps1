$ErrorActionPreference='Stop'
$root='D:\wifi_presence_dataset\analysis\udp_laptop_check'
Start-Transcript -Path "$root\ip_alias_admin.log" -Force
try {
 $nic=Get-NetAdapter -Name 'Wi-Fi'
 $idx=$nic.InterfaceIndex
 if($nic.Name -ne 'Wi-Fi' -or $nic.InterfaceDescription -ne 'MediaTek Wi-Fi 6 MT7921 Wireless LAN Card'){throw 'Interface identity changed'}
 $before=@{
  addresses=@(Get-NetIPAddress -InterfaceIndex $idx -AddressFamily IPv4 | Select-Object IPAddress,PrefixLength,PrefixOrigin)
  dhcp=(Get-NetIPInterface -InterfaceIndex $idx -AddressFamily IPv4).Dhcp.ToString()
  gateway=@(Get-NetRoute -InterfaceIndex $idx -DestinationPrefix '0.0.0.0/0' | Select-Object NextHop,RouteMetric)
  dns=@((Get-DnsClientServerAddress -InterfaceIndex $idx -AddressFamily IPv4).ServerAddresses)
 }
 $before | ConvertTo-Json -Depth 5 | Set-Content "$root\ip_before.json"
 if('192.168.1.239' -notin $before.addresses.IPAddress -or $before.dhcp -ne 'Enabled'){throw 'Expected DHCP primary IP not found'}
 netsh interface ipv4 set interface interface=$idx dhcpstaticipcoexistence=enabled store=active
 if($LASTEXITCODE -ne 0){throw 'Cannot enable DHCP/static coexistence'}
 if(-not(Get-NetIPAddress -InterfaceIndex $idx -IPAddress 192.168.1.89 -ErrorAction SilentlyContinue)){
  netsh interface ipv4 add address name=$idx address=192.168.1.89/24 store=active skipassource=true
  if($LASTEXITCODE -ne 0){throw 'Cannot add alias'}
 }
 Start-Sleep -Seconds 5
 $after=@{
  addresses=@(Get-NetIPAddress -InterfaceIndex $idx -AddressFamily IPv4 | Select-Object IPAddress,PrefixLength,PrefixOrigin,AddressState,SkipAsSource)
  dhcp=(Get-NetIPInterface -InterfaceIndex $idx -AddressFamily IPv4).Dhcp.ToString()
  gateway=@(Get-NetRoute -InterfaceIndex $idx -DestinationPrefix '0.0.0.0/0' | Select-Object NextHop,RouteMetric)
  dns=@((Get-DnsClientServerAddress -InterfaceIndex $idx -AddressFamily IPv4).ServerAddresses)
 }
 $after | ConvertTo-Json -Depth 5 | Set-Content "$root\ip_after.json"
 if('192.168.1.239' -notin $after.addresses.IPAddress -or '192.168.1.89' -notin $after.addresses.IPAddress -or $after.dhcp -ne $before.dhcp){throw 'IP/DHCP verification failed'}
 if(($before.gateway | ConvertTo-Json -Compress) -ne ($after.gateway | ConvertTo-Json -Compress)){throw 'Gateway changed'}
 if(($before.dns -join ',') -ne ($after.dns -join ',')){throw 'DNS changed'}
 if((Get-NetIPAddress -InterfaceIndex $idx -IPAddress 192.168.1.89).AddressState -ne 'Preferred'){throw 'Alias not Preferred; possible address conflict'}
 'PASS' | Set-Content "$root\ip_alias_status.txt"
} catch {
 $_ | Out-String | Set-Content "$root\ip_alias_status.txt"
 Write-Error $_ -ErrorAction Continue
} finally { Stop-Transcript }

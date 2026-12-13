function Assert-LoopbackPortAvailable([int]$Port) {
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $Port)
    $listener.ExclusiveAddressUse = $true
    try {
        $listener.Start()
    } catch [System.Net.Sockets.SocketException] {
        throw "Cannot bind 127.0.0.1:${Port}. Stop the service using that port or choose a different port."
    } finally {
        $listener.Stop()
    }
}

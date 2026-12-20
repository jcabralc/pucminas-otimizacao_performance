# Grava o clock e quantos núcleos os outros programas do Windows usam.
# Com -Esperar, só termina quando a máquina ficar livre (menos de 0,8 núcleo por 30 s).
param([string]$Saida, [string]$Parar, [switch]$Esperar, [double]$Limite = 0.8)
$ErrorActionPreference = 'SilentlyContinue'
$antes = @{}; $t = Get-Date; $ultimos = @()
Get-Process | ForEach-Object { $antes[$_.Id] = $_.CPU }
if ($Saida) { "hora,clock_pct_da_base,nucleos_outros_programas" | Out-File $Saida -Encoding ascii }
while ($true) {
    if ($Parar -and (Test-Path $Parar)) { exit }
    Start-Sleep 5
    $agora = Get-Date; $s = ($agora - $t).TotalSeconds; $t = $agora; $soma = 0.0
    Get-Process | Where-Object { $_.CPU -and $_.Name -notlike 'vmmem*' } | ForEach-Object {
        if ($antes.ContainsKey($_.Id)) { $soma += [math]::Max(0, $_.CPU - $antes[$_.Id]) / $s }
        $antes[$_.Id] = $_.CPU
    }
    if ($Esperar) {
        $ultimos = @($ultimos + $soma | Select-Object -Last 6)
        if ($ultimos.Count -eq 6 -and ($ultimos | Measure-Object -Average).Average -lt $Limite) { exit }
        continue
    }
    $c = Get-CimInstance Win32_PerfFormattedData_Counters_ProcessorInformation -Filter "Name='_Total'"
    [string]::Format([Globalization.CultureInfo]::InvariantCulture, "{0:HH:mm:ss},{1},{2:F2}",
        $agora, $c.PercentProcessorPerformance, $soma) | Out-File $Saida -Append -Encoding ascii
}

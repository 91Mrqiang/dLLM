[CmdletBinding()]
param(
    [string]$Url = "https://huggingface.co/jdeschena/s-flm/resolve/main/tinygsm/mdlm.ckpt?download=true",
    [string]$OutputDir = (Join-Path $PSScriptRoot "..\checkpoints\base\sflm\tinygsm"),
    [string]$ExpectedSha256 = "251b4c935424622c13d75712cfefef0cae6829ad7bab6b712e009fc372bf1583",
    [long]$ExpectedBytes = 2688828376,
    [string]$ProxyUrl = $env:HTTPS_PROXY,
    [int]$ChunkSizeMiB = 64,
    [int]$MaxRetries = 8,
    [switch]$Restart
)

$ErrorActionPreference = "Stop"
$OutputDir = [IO.Path]::GetFullPath($OutputDir)
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$destination = Join-Path $OutputDir "mdlm.ckpt"
$partial = "$destination.part"
$chunkPath = "$destination.chunk"
$chunkSize = [long]$ChunkSizeMiB * 1MB

function Test-DownloadedFile {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    $item = Get-Item -LiteralPath $Path
    if ($item.Length -ne $ExpectedBytes) { return $false }
    $hash = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($hash -ne $ExpectedSha256.ToLowerInvariant()) { return $false }
    Write-Host "Verified: $Path"
    Write-Host "SHA256: $hash"
    return $true
}

function Invoke-RangeDownload {
    param([long]$Start, [long]$End)
    $expectedChunkBytes = $End - $Start + 1
    for ($attempt = 1; $attempt -le $MaxRetries; $attempt++) {
        if (Test-Path -LiteralPath $chunkPath) { Remove-Item -LiteralPath $chunkPath -Force }
        $curlArgs = @(
            "-L", "--fail", "--silent", "--show-error",
            "--connect-timeout", "30", "--max-time", "600",
            "--range", "$Start-$End",
            "--output", $chunkPath, $Url
        )
        if ($ProxyUrl) { $curlArgs = @("-x", $ProxyUrl) + $curlArgs }
        & curl.exe @curlArgs
        $exitCode = $LASTEXITCODE
        if ($exitCode -eq 0 -and (Test-Path -LiteralPath $chunkPath)) {
            $actual = (Get-Item -LiteralPath $chunkPath).Length
            if ($actual -eq $expectedChunkBytes) { return }
            Write-Warning "Chunk $Start-$End has $actual/$expectedChunkBytes bytes (attempt $attempt/$MaxRetries)"
        } else {
            Write-Warning "Range request failed with curl exit code $exitCode (attempt $attempt/$MaxRetries)"
        }
        Start-Sleep -Seconds ([Math]::Min(2 * $attempt, 15))
    }
    throw "Failed to download byte range $Start-$End after $MaxRetries attempts"
}

if (Test-DownloadedFile -Path $destination) { return }
if ($Restart -and (Test-Path -LiteralPath $partial)) {
    Write-Output "Removing previous partial file because -Restart was specified"
    Remove-Item -LiteralPath $partial -Force
}

if (Test-Path -LiteralPath $partial) {
    $offset = (Get-Item -LiteralPath $partial).Length
    if ($offset -gt $ExpectedBytes) {
        Write-Warning "Partial file exceeds expected size; restarting from zero"
        Remove-Item -LiteralPath $partial -Force
        $offset = 0
    }
} else {
    $offset = 0
}

if ($ProxyUrl) { Write-Output "Using proxy: $ProxyUrl" }
Write-Output ("Resuming at {0:N0} / {1:N0} bytes ({2:P1})" -f $offset, $ExpectedBytes, ($offset / [double]$ExpectedBytes))

while ($offset -lt $ExpectedBytes) {
    $end = [Math]::Min($offset + $chunkSize - 1, $ExpectedBytes - 1)
    Invoke-RangeDownload -Start $offset -End $end

    $chunkItem = Get-Item -LiteralPath $chunkPath
    $stream = [IO.File]::Open($partial, [IO.FileMode]::Append, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try {
        $chunkStream = [IO.File]::OpenRead($chunkPath)
        try { $chunkStream.CopyTo($stream) } finally { $chunkStream.Dispose() }
        $stream.Flush($true)
    } finally {
        $stream.Dispose()
    }
    Remove-Item -LiteralPath $chunkPath -Force
    $offset = (Get-Item -LiteralPath $partial).Length
    Write-Output ("Downloaded {0:N0} / {1:N0} bytes ({2:P1})" -f $offset, $ExpectedBytes, ($offset / [double]$ExpectedBytes))
}

if (-not (Test-DownloadedFile -Path $partial)) {
    $actualHash = (Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash.ToLowerInvariant()
    throw "Downloaded file failed SHA256 validation. Actual: $actualHash"
}

if (Test-Path -LiteralPath $destination) { Remove-Item -LiteralPath $destination -Force }
Move-Item -LiteralPath $partial -Destination $destination
Write-Output "Saved model checkpoint: $destination"

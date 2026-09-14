param(
    [string]$ServerPath = ".\target\debug\ferrum-server.exe",
    [string]$ModelPath = "tests\fixtures\tiny_v1.ferrum",
    [int]$Port = 5263,
    [switch]$UseEnvConfig
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $ServerPath)) {
    throw "server binary not found: $ServerPath"
}

if (-not (Test-Path $ModelPath)) {
    throw "model fixture not found: $ModelPath"
}

$stdout = Join-Path $env:TEMP "ferrum-server-smoke.out.log"
$stderr = Join-Path $env:TEMP "ferrum-server-smoke.err.log"
$startInfo = [System.Diagnostics.ProcessStartInfo]::new()
$startInfo.FileName = (Resolve-Path $ServerPath).Path
$startInfo.UseShellExecute = $false
$startInfo.CreateNoWindow = $true
$startInfo.RedirectStandardOutput = $true
$startInfo.RedirectStandardError = $true
$modelFullPath = (Resolve-Path $ModelPath).Path
$previousEnv = @{}
if ($UseEnvConfig) {
    foreach ($name in @("FERRUM_MODEL_PATH", "FERRUM_HOST", "FERRUM_PORT")) {
        $previousEnv[$name] = [Environment]::GetEnvironmentVariable($name, "Process")
    }
    $env:FERRUM_MODEL_PATH = $modelFullPath
    $env:FERRUM_HOST = "127.0.0.1"
    $env:FERRUM_PORT = "$Port"
} else {
    $startInfo.Arguments = "--model `"$modelFullPath`" --host 127.0.0.1 --port $Port"
}

$process = [System.Diagnostics.Process]::new()
$process.StartInfo = $startInfo
$null = $process.Start()

try {
    $base = "http://127.0.0.1:$Port"
    $ready = $false
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        try {
            $health = Invoke-RestMethod -Uri "$base/health" -Method Get -TimeoutSec 1
            $ready = $true
            break
        } catch {
            Start-Sleep -Milliseconds 200
        }
    }

    if (-not $ready) {
        throw "server did not become ready"
    }

    $readyResponse = Invoke-RestMethod -Uri "$base/ready" -Method Get -TimeoutSec 1
    $models = Invoke-RestMethod -Uri "$base/v1/models" -Method Get -TimeoutSec 1

    $body = @{
        prompt = "hello"
        max_new_tokens = 3
        temperature = 0.0
    } | ConvertTo-Json

    $generate = Invoke-RestMethod `
        -Uri "$base/generate" `
        -Method Post `
        -Body $body `
        -ContentType "application/json" `
        -TimeoutSec 5

    $metrics = Invoke-RestMethod -Uri "$base/metrics" -Method Get -TimeoutSec 1
    $prometheusMetrics = Invoke-WebRequest `
        -Uri "$base/metrics/prometheus" `
        -Method Get `
        -UseBasicParsing `
        -TimeoutSec 1

    $tokenize = Invoke-RestMethod `
        -Uri "$base/tokenize" `
        -Method Post `
        -Body (@{ text = "hello world" } | ConvertTo-Json) `
        -ContentType "application/json" `
        -TimeoutSec 5

    $detokenize = Invoke-RestMethod `
        -Uri "$base/detokenize" `
        -Method Post `
        -Body (@{ tokens = @(1, 2) } | ConvertTo-Json) `
        -ContentType "application/json" `
        -TimeoutSec 5

    $chatBody = @{
        model = $models.data[0].id
        messages = @(
            @{ role = "user"; content = "hello" }
        )
        max_tokens = 3
        temperature = 0.0
    } | ConvertTo-Json -Depth 6

    $chat = Invoke-RestMethod `
        -Uri "$base/v1/chat/completions" `
        -Method Post `
        -Body $chatBody `
        -ContentType "application/json" `
        -TimeoutSec 5

    $chatStreamBody = @{
        model = $models.data[0].id
        messages = @(
            @{ role = "user"; content = "hello" }
        )
        max_tokens = 3
        temperature = 0.0
        stream = $true
    } | ConvertTo-Json -Depth 6

    $chatStream = Invoke-WebRequest `
        -Uri "$base/v1/chat/completions" `
        -Method Post `
        -Body $chatStreamBody `
        -ContentType "application/json" `
        -UseBasicParsing `
        -TimeoutSec 5

    $stream = Invoke-WebRequest `
        -Uri "$base/generate/stream" `
        -Method Post `
        -Body $body `
        -ContentType "application/json" `
        -UseBasicParsing `
        -TimeoutSec 5

    [pscustomobject]@{
        env_config = [bool]$UseEnvConfig
        health = $health
        ready = $readyResponse
        models = $models
        generate = $generate
        metrics = $metrics
        prometheus_contains_requests = $prometheusMetrics.Content.Contains("ferrum_requests_total")
        tokenize = $tokenize
        detokenize = $detokenize
        chat = $chat
        stream_contains_done = $stream.Content.Contains("event: done")
        chat_stream_contains_done = $chatStream.Content.Contains("data: [DONE]")
    } | ConvertTo-Json -Depth 6
} finally {
    if ($process -and -not $process.HasExited) {
        $process.Kill()
    }
    if ($process) {
        $process.WaitForExit()
        $process.StandardOutput.ReadToEnd() | Set-Content -Path $stdout
        $process.StandardError.ReadToEnd() | Set-Content -Path $stderr
    }
    if ($UseEnvConfig) {
        foreach ($name in $previousEnv.Keys) {
            if ($null -eq $previousEnv[$name]) {
                Remove-Item -Path "Env:\$name" -ErrorAction SilentlyContinue
            } else {
                Set-Item -Path "Env:\$name" -Value $previousEnv[$name]
            }
        }
    }
}

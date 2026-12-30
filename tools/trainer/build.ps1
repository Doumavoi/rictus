# Builds the trainer with the ROCm backend (AMD HIP SDK). Adjust HIP_PATH / GCN_ARCH_NAME for your machine.
$env:HIP_PATH = if ($env:HIP_PATH) { $env:HIP_PATH } else { "C:\Program Files\AMD\ROCm\7.2" }
$env:GCN_ARCH_NAME = if ($env:GCN_ARCH_NAME) { $env:GCN_ARCH_NAME } else { "gfx1201" }
$env:PATH = "$env:HIP_PATH\bin;$env:PATH"
Set-Location $PSScriptRoot
cargo build --release

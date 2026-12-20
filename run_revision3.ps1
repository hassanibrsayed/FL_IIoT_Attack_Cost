# Third-round revision experiments (editor and Reviewer 3, December 2026): BOBA (Bao, Wu & He, AISTATS 2024).
# Every step is safe to stop and re-run: finished runs are skipped. Run one step with:  .\run_revision3.ps1 -Step 2
#   Step 1  BOBA on Edge-IIoTset, K = 10, IID / Dir(0.5) / Dir(0.1), 10 seeds, adaptive attacker   (boba_edge\)
#   Step 2  BOBA on CIC-IoT2023,  K = 10, IID / Dir(0.5) / Dir(0.1), 5 seeds                        (boba_cic\)
#   Step 3  clean baselines of the BOBA variant with the subspace from server data only            (bobasrv_edge\, bobasrv_cic\)
#   Step 4  BOBA on Edge-IIoTset, K = 20, f = 5 (full C - 1 = 14 dimensional subspace), IID / Dir(0.1), 5 seeds (boba_k20_edge\)
# All runs use --static none, so every clean baseline is retrained with the same settings as its attacked runs.
param([int]$Step = 0)
$py = "C:\Users\hassa\anaconda3\python.exe"
$env:PYTHONPATH = Join-Path $PSScriptRoot "deps"
Set-Location $PSScriptRoot
$edge = "archive (8)/DNN-EdgeIIoT-dataset.csv"
$cic = "ciciot_sample.csv"
$common = @("--static", "none", "--static-breaks", "none", "--fl-rows", "100000")
$strats = @("boost1", "boostK", "lie1", "lie25", "rev3", "revn", "boostn", "blend5", "blend8", "revblend", "subu", "subrev")

if ($Step -eq 0 -or $Step -eq 1) {
    & $py adaptive_attack.py --data $edge @common --aggs boba --strategies @strats --seeds 10 `
        --out boba_edge 2>$null | Tee-Object -Append -FilePath boba_edge.log
}
if ($Step -eq 0 -or $Step -eq 2) {
    & $py adaptive_attack.py --data $cic @common --crit bd --aggs boba --strategies @strats --seeds 5 `
        --out boba_cic 2>$null | Tee-Object -Append -FilePath boba_cic.log
}
if ($Step -eq 0 -or $Step -eq 3) {
    & $py adaptive_attack.py --data $edge @common --aggs boba_srv --max-mal 0 --seeds 5 `
        --out bobasrv_edge 2>$null | Tee-Object -Append -FilePath bobasrv_edge.log
    & $py adaptive_attack.py --data $cic @common --crit bd --aggs boba_srv --max-mal 0 --seeds 5 `
        --out bobasrv_cic 2>$null | Tee-Object -Append -FilePath bobasrv_cic.log
}
if ($Step -eq 0 -or $Step -eq 4) {
    & $py adaptive_attack.py --data $edge @common --clients 20 --max-mal 10 --boba-f 5 --parts iid dir0.1 --aggs boba `
        --strategies @strats --seeds 5 --out boba_k20_edge 2>$null | Tee-Object -Append -FilePath boba_k20_edge.log
}

# Second-round revision experiments (reviewer comments, December 2026), in order of priority.
# Every step is safe to stop and re-run: finished runs are skipped. Run one step with:  .\run_revision2.ps1 -Step 3
#   Step 1  convergence curves: clean models evaluated after every round, 100 rounds, 3 seeds   (curve_edge\, curve_cic\)
#   Step 2  matched quality, IID side: IID trained for only 1, 2, 3 or 5 rounds so that its clean macro-F1 falls to
#           the Dir(0.1) level, then attacked as before                                          (qm_iid_r*_edge\, qm_iid_r*_cic\)
#   Step 3  matched quality, non-IID side: Dir(0.1) trained for 60 rounds instead of 30 (CIC-IoT2023, 10 seeds)
#                                                                                                  (qm_dir01_r60_cic\)
#   Step 4  larger federation: K = 20 clients, m up to 10, CIC-IoT2023, IID and Dir(0.1), 5 seeds  (k20_cic\)
#   Step 5  matched quality, non-IID side on Edge-IIoTset (5 seeds)                                 (qm_dir01_r60_edge\)
# All runs use --static none, so every clean baseline is retrained with the same settings as its attacked runs.
param([int]$Step = 0)
$py = "C:\Users\hassa\anaconda3\python.exe"
$env:PYTHONPATH = Join-Path $PSScriptRoot "deps"
Set-Location $PSScriptRoot
$edge = "archive (8)/DNN-EdgeIIoT-dataset.csv"
$cic = "ciciot_sample.csv"
$common = @("--static", "none", "--static-breaks", "none", "--fl-rows", "100000")

if ($Step -eq 0 -or $Step -eq 1) {
    & $py adaptive_attack.py --data $cic @common --crit bd --curve --aggs median trimmed --rounds 100 --seeds 3 `
        --out curve_cic 2>$null | Tee-Object -Append -FilePath curve_cic.log
    & $py adaptive_attack.py --data $edge @common --curve --aggs median trimmed --rounds 100 --seeds 3 `
        --out curve_edge 2>$null | Tee-Object -Append -FilePath curve_edge.log
}
if ($Step -eq 0 -or $Step -eq 2) {
    foreach ($r in 1, 2, 3, 5) {
        & $py adaptive_attack.py --data $cic @common --crit bd --parts iid --rounds $r --aggs median trimmed --seeds 10 `
            --out "qm_iid_r${r}_cic" 2>$null | Tee-Object -Append -FilePath "qm_iid_r${r}_cic.log"
        & $py adaptive_attack.py --data $edge @common --parts iid --rounds $r --aggs median trimmed --seeds 10 `
            --out "qm_iid_r${r}_edge" 2>$null | Tee-Object -Append -FilePath "qm_iid_r${r}_edge.log"
    }
}
if ($Step -eq 0 -or $Step -eq 3) {
    & $py adaptive_attack.py --data $cic @common --crit bd --parts dir0.1 --rounds 60 --aggs median trimmed --seeds 10 `
        --out qm_dir01_r60_cic 2>$null | Tee-Object -Append -FilePath qm_dir01_r60_cic.log
}
if ($Step -eq 0 -or $Step -eq 4) {
    & $py adaptive_attack.py --data $cic @common --crit bd --clients 20 --max-mal 10 --parts iid dir0.1 --rounds 30 `
        --aggs median trimmed cclip --strategies boostK rev3 lie1 lie25 revn boostn revblend --seeds 5 `
        --out k20_cic 2>$null | Tee-Object -Append -FilePath k20_cic.log
}
if ($Step -eq 0 -or $Step -eq 5) {
    & $py adaptive_attack.py --data $edge @common --parts dir0.1 --rounds 60 --aggs median trimmed --seeds 5 `
        --out qm_dir01_r60_edge 2>$null | Tee-Object -Append -FilePath qm_dir01_r60_edge.log
}

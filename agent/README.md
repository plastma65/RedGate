# agent/

The red-team side of RedGate. The loop is: recon -> attack -> rulegen -> attack again -> report.

| Module | Purpose |
|---|---|
| `recon.py` | Classify sensitive columns (heuristic or local LLM). `--rename` hides column names to test whether it judges by values. |
| `attacks/vin_probe.py` | Find raw VINs/phone numbers and reverse unsalted tokens. |
| `attacks/reident_gps.py` | Locate homes and workplaces from trip ends. |
| `rulegen.py` | Turn findings into verified rules and measure what still leaks. |
| `privacy_sweep.py` | Compare protected-zone sizes against an informed attacker. |
| `report.py` | Write the pentest report. |

To add an attack, create `attacks/<name>.py` with `attack()`, `evaluate()` and `main()`, then map its findings in
`rulegen.collect_findings()`.

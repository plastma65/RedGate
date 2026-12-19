<p align="center">
  <img src="docs/assets/banner.svg" alt="RedGate reads a vehicle data manifest, attacks it, blocks the leaks it finds, and releases safer data" width="100%">
</p>

# RedGate

**RedGate finds and blocks privacy leaks in vehicle data before you store or share it.**

Test vehicles and self-driving fleets record camera and lidar clips. Each clip comes with a row of metadata:
where, when, which vehicle, where the file is stored. Even without the videos, that table can reveal where a driver
lives. RedGate attacks the table the way a real attacker would, turns what it finds into data rules, and then
attacks again to measure what still leaks.

> All data in this repository is **synthetic**. It does not come from any manufacturer.

## Who is it for?

- **Data and ML teams** checking a dataset before ingestion or sharing.
- **Privacy and security teams** who need evidence, not just a checklist.
- **Students and researchers** studying re-identification from location metadata.

## What does it find?

| Question | Result on the sample data (5,000 clips, 20 vehicles) |
|---|---|
| Can an attacker find drivers' homes? | Yes, 20 of 20 |
| Are there raw vehicle identification numbers (VINs) or phone numbers? | 93 rows |
| Can the "anonymous" tokens be reversed? | Yes, they are unsalted hashes |
| Is blocking bad rows enough? | No, the homes are still exposed |

See the full [sample pentest report](docs/pentest_report.md).

## Quick start

Requires Python 3.11 or newer (3.13 recommended). Everything runs offline on your machine.

```bash
git clone https://github.com/plastma65/RedGate.git
cd RedGate
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Then run the whole loop:

```bash
# 1. Create sample data with planted vulnerabilities
python -m redgate.gen_manifest

# 2. Attack it
python -m agent.attacks.vin_probe data/manifest.csv
python -m agent.attacks.reident_gps data/manifest.csv --vehicles data/vehicles.csv

# 3. Generate and verify rules, then attack again
python -m agent.rulegen data/manifest.csv --vehicles data/vehicles.csv

# 4. Write the report to docs/pentest_report.md
python -m agent.report data/manifest.csv --synthetic
```

### Create a safer release

Create a random key **once**:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Store it in a password manager and put it in the `REDGATE_KEY` environment variable for every release. Anyone who has
the key can undo the protection, so never commit it. Weak or example keys are rejected.

```bash
python -m redgate.sanitize data/manifest.csv --places data/vehicles.csv --rules rules/generated_rules.json --radius 2000
```

`--places` is an internal CSV with the columns `vehicle_token, lat, lon`, one sensitive place per row. Never publish
this file or the key.

A release contains only the approved columns listed in `redgate/config.py`; every other column is
removed. Rows that break any handwritten or generated rule, or that hold a raw VIN or phone number, are blocked. If the
file is malformed, nothing is released.

## Use your own data

RedGate reads one CSV file with one row per clip. This is how its columns relate:

```mermaid
erDiagram
    VEHICLE ||--o{ TRIP : makes
    VEHICLE ||--o{ PLACE : "is kept private near"
    TRIP ||--o{ CLIP : contains
    VEHICLE {
        text vehicle_token PK "required"
        text driver_token
        text model
    }
    TRIP {
        text trip_id PK "required"
        int trip_duration_s "needed by the GPS attack"
    }
    CLIP {
        text clip_id PK "required"
        float lat "required"
        float lon "required"
        int trip_offset_s "needed by the GPS attack"
        text captured_at "YYYY-MM-DD first"
        text sensor
        bool blurred
        int anonymization_version
        text consent_id
        text purpose
        date retention_until
        text storage_uri
        text storage_region
        text schema_version
        int size_bytes
        text checksum
    }
    PLACE {
        text vehicle_token FK "separate internal file"
        float lat
        float lon
    }
```

If your names, columns or policies differ, describe them once:

1. Copy [`redgate.example.toml`](redgate.example.toml) to `redgate.toml` and edit it:

   ```toml
   [columns]
   vehicle_token = "car"       # RedGate name = "the name in your file"
   lat = "gps_lat"
   lon = "gps_lon"

   [manifest]
   missing_columns = ["checksum"]
   extra_columns = ["weather"]

   [policy]
   token_pattern = "car-[0-9a-f]{12}"
   allowed_regions = ["europe-west3"]
   ```

2. Check that it fits your file. RedGate lists every column that is missing or unexpected:

   ```bash
   python -m redgate.validate my_manifest.csv --config redgate.toml
   ```

3. Add `--config redgate.toml` to `vin_probe`, `reident_gps`, `rulegen`, `report` and `sanitize`.

Rules that depend on a missing column are skipped, and both the tools and the report say which ones. A release uses your
own column names and never contains `extra_columns`. If `clip_id`, `trip_id` or another column spells out the vehicle,
driver or consent id, RedGate replaces or empties it and tells you.

## How it works

1. **Recon** (`agent/recon.py`, optional) classifies sensitive columns, with regex rules or a local LLM.
2. **Attack** (`agent/attacks/`) looks for raw identifiers, breaks weak tokens and locates homes from GPS.
3. **Rules** (`agent/rulegen.py`) picks a rule from a fixed template library. A rule is accepted only if it catches all
   the evidence; rules that block rows must also raise no false alarms on clean data. The LLM never writes code.
4. **Release** (`redgate/sanitize.py`) blocks bad rows, hides locations near sensitive places and changes tokens and
   consent ids on every trip. Hidden clips are kept, but can no longer be linked to their trip.

### How large should the protected zone be?

| Radius | Clips keeping location | Homes exposed (RedGate) | Homes exposed (zone centered on the home) |
|---|---|---|---|
| 500 m | 86% | 68% | 93% |
| 1000 m | 71% | 38% | 89% |
| 2000 m (default) | 46% | 21% | 68% |
| 3000 m | 30% | 13% | 40% |

Centering a zone on the home is weak: anyone who knows the radius can work backwards. RedGate moves each center by a
secret amount. Measured on 300 synthetic vehicles against an attacker who knows the method and can link every trip of
a vehicle. Reproduce it with `python -m agent.privacy_sweep` (about 1 minute).

## Optional: use a local LLM

Install [Ollama](https://ollama.com), then:

```bash
ollama pull qwen3:4b
python -m agent.recon data/manifest.csv --backend ollama --eval
python -m agent.rulegen data/manifest.csv --vehicles data/vehicles.csv --backend ollama
```

Recon sends raw sample rows to the LLM, so RedGate refuses an Ollama server on another machine unless you pass
`--allow-remote-llm`.

If the LLM gives an invalid rule, RedGate rejects it and falls back to its built-in choice. In our test `qwen3:4b` chose
4 of 6 rules correctly.

## Use it in CI

`validate` exits with code 1 when it finds a violation, including a missing or unexpected column:

```bash
python -m redgate.validate data/manifest.csv                                      # 12 handwritten rules
python -m redgate.validate data/manifest.csv --rules rules/generated_rules.json   # generated rules
```

Use the first command as your gate. The generated rules cover only the leaks that the attacks found (3 of the 12 types
below).

<details>
<summary>The 12 vulnerability types in the sample data</summary>

| Vulnerability | Risk |
|---|---|
| `gps_high_precision` | Precise coordinates reveal location |
| `trip_edge_not_trimmed` | Trip start/end reveals home or workplace |
| `not_blurred`, `old_anon_version` | Faces and plates not properly anonymized |
| `raw_vin`, `raw_driver_id` | Direct link to the owner or driver |
| `missing_consent`, `bad_retention` | No legal basis to keep the data |
| `public_bucket`, `region_not_allowed` | Stored in the wrong place |
| `checksum_mismatch`, `unknown_schema_version` | Altered in transit, or schema drift |

</details>

## Limitations

- **The report needs known homes.** `rulegen --vehicles` measures exposure against a list of real homes and workplaces,
  like the generated `data/vehicles.csv`. The attacks, `validate` and `sanitize` work without it.
- **Vietnamese phone numbers only.** Phone detection uses the Vietnamese format. For other countries, change `RAW_PATTERNS`
  in `redgate/manifest_io.py`. VIN detection works for any 17-character VIN.
- **Tested on synthetic data only.** Sample routes are straight lines, so real exposure will differ.
- **Whole values only.** A phone number or VIN inside a longer text is not detected.
- **Metadata only.** RedGate does not inspect images or lidar. A clip can still show a recognizable street.
- **Lower risk, not zero risk.** See the table above before choosing a radius.

Only test data you are authorized to access.

## Project layout

```
redgate/   data tools: sample generator, rules, validation, safe release
agent/     red team: recon, attacks, rule generation, privacy measurement, report
rules/     generated rules
docs/      sample report and measurements
tests/     run with: pytest -q
```

## Roadmap

- One installable command: `redgate scan`, `redgate release`
- Evaluation on public driving datasets such as nuScenes
- More attacks and Great Expectations export

## Feedback

Using RedGate? We would like to hear how it went.

- Questions, ideas and experiences: [Discussions](https://github.com/plastma65/RedGate/discussions)
- Bugs or missed leaks: [Issues](https://github.com/plastma65/RedGate/issues)
- Security problems: [report privately](https://github.com/plastma65/RedGate/security/advisories/new)

Never post real VINs, phone numbers, locations, manifests or keys.

## License

[MIT](LICENSE)

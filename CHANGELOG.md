# Changelog

## Unreleased

- Use your own manifest: describe column names, absent columns and policy in a TOML file and pass `--config`.
- Safer releases: ids that reveal the trip or vehicle are replaced, columns that spell out an id are emptied, and
  hidden clips keep a date only if it is in ISO format.
- The report says that data is synthetic only with `--synthetic`.

## v0.1.0

First public release of RedGate: find and block privacy leaks in vehicle data before you store or share it.

**What it does**
- Finds raw vehicle identification numbers (VINs) and phone numbers, reversible tokens, and homes or workplaces exposed by GPS.
- Turns findings into verified data rules, then attacks again to measure what still leaks.
- Creates a safer release: approved columns only, locations near sensitive places hidden, tokens changed on every trip.
- Writes a Markdown pentest report. Runs offline, with an optional local LLM through Ollama.

**Good to know**
- Tested on synthetic data only, with fixed column names and Vietnamese phone formats.
- It lowers risk but does not remove it. Read the limitations in the README before using it on real data.

Feedback is welcome in Discussions and Issues. Please never post real data.

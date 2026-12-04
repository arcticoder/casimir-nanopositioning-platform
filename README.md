# casimir-nanopositioning-platform

Research code for a Casimir-aware nanopositioning concept: force models with material and polymer-inspired corrections, a multi-physics digital-twin layer, uncertainty-quantification (UQ) and sensitivity scripts, and control and estimation examples.

**Status: simulation and prototype-analysis code. The platform has not been built or characterised as hardware.** The resolution, drift and bandwidth figures in the older README (for example "~0.05 nm" resolution) come from the author's test conditions and simulations. They are not reproduced by this repo's current files, and they should be checked against the raw outputs in `docs/` before anyone cites them.

## Layout

| Area | Location | Notes |
|---|---|---|
| Source | `src/` | Force models, digital-twin components, control and estimation code |
| Examples | `example_usage.py`, `digital_twin_framework_demo.py`, `validated_mathematical_formulations_demo.py` | Demonstration scripts |
| UQ | `casimir_uq_resolution.py`, `frequency_dependent_uq.py`, `nanometer_statistical_coverage_validator.py`, `validate_uq_fixes.py` | UQ and coverage checks |
| Integration test | `comprehensive_system_integration_test.py` | End-to-end check of the modules |
| Results | `validation_results/`, `*.json` | Saved outputs from earlier runs |
| Docs | `docs/` and the top-level `*SUMMARY*.md` / `*REPORT*.md` files | Historical status reports; check them against the code |

## Setup

```bash
pip install -r requirements.txt
```

## Running

```bash
python example_usage.py
python digital_twin_framework_demo.py
python comprehensive_system_integration_test.py
python nanometer_statistical_coverage_validator.py
```

## Limitations

- Casimir-force values depend on material dispersion data and gap geometry. The models use simplified forms.
- Digital-twin latency and fidelity depend on the hardware and network, which are not modelled here.
- UQ results depend on the input distributions chosen in each script. Coverage numbers apply only to those inputs.
- The repo has no hardware interface and no certified control system.

## Licence

This repository has no LICENSE file, so its licence is not stated. Ask the author before reusing the code.

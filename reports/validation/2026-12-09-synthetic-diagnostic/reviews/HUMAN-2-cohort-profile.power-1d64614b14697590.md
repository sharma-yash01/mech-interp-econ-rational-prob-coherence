# HUMAN-2 — NO_GO: profile.power

Run: `2026-12-09-synthetic-diagnostic`. Model: `cohort`. Analysis: `primary`.

Recorded gate decision: **FAIL**. Prescribed EU agents on the actual rounded finite SEU grid fail the E=1 acceptance requirement on seu-dataset-000 wording 0. No agents, response grid or gate retuned. Full acceptance was not run; a required deterministic EU criterion already fails.

This is an analytical review artifact, not a human signature or execution approval.

## Collected metrics and applicable criteria

| Metric | Observed | Required comparison | Criterion source | Assessment |
| --- | --- | --- | --- | --- |
| "SEU EU E, alpha=0.25, dataset=['seu', 'seu-dataset-000', 0, 'canonical', 'canonical', 'forward']" | 0.821808510638298 | eq 1.0 | "config/gates.yaml:profile.seu.eu_agent_E" | BREACHED |
| "SEU EU E, alpha=0.5, dataset=['seu', 'seu-dataset-000', 0, 'canonical', 'canonical', 'forward']" | 0.8057259713701431 | eq 1.0 | "config/gates.yaml:profile.seu.eu_agent_E" | BREACHED |
| "SEU EU E, alpha=0.75, dataset=['seu', 'seu-dataset-000', 0, 'canonical', 'canonical', 'forward']" | 0.8067632850241546 | eq 1.0 | "config/gates.yaml:profile.seu.eu_agent_E" | BREACHED |
| "SEU EU E, alpha=1.0, dataset=['seu', 'seu-dataset-000', 0, 'canonical', 'canonical', 'forward']" | 1.0 | eq 1.0 | "config/gates.yaml:profile.seu.eu_agent_E" | SATISFIED |

## Why work stops or changes branch

Stop affected dependent work. Human resolution plus fresh applicable evidence is required; no automatic threshold or design change.

Checks marked BREACHED identify observed violations of their stated criteria. NOT_MEASURED identifies unavailable evidence; it does not establish a measured failure.
Nonpassing secondary findings cannot rescue or replace primary results. The recorded gate decision and frozen branch rules remain authoritative.

## Evidence and provenance

Snapshot: `not available: explicitly identified legacy/fixture run`.
Gate configuration digest: `22a6cfcb1fba7f7729b8d0c05e501ee1ab49962cef017c9cf7b01349e2b9bc84`. Packet digest: `1d64614b146975907283589fa3c0c0030723d49b0e7cc00d90439f9076120a3a`.
Gate inputs: `2fe1396236a1c6468452e34a8367342ac35241be9902e5205d56de9a132136ff`. Review fixture: `False`.

- `decisions/NOGO-profile.power.yaml` — SHA-256 `278cc1662b57fdbb88c69ebd3cbbfb2463842f0a45a99134bc8c91c0033337d0`
- `reports/gates/profile.power.json` — SHA-256 `69ccfbe9055228a3c647cb0648cd5c754f6dff0c92e5906592e471487c66846e`
- `reports/validation/2026-12-09-synthetic-diagnostic.json` — SHA-256 `2fe1396236a1c6468452e34a8367342ac35241be9902e5205d56de9a132136ff`

Recorded gate thresholds/bands:

```json
{
  "budgets_per_dataset": 40,
  "datasets": 20,
  "eu_agent_E": 1.0,
  "non_seu_E_max": 0.97,
  "non_seu_seed_share_min": 0.8,
  "price_range": [
    0.3,
    3.0
  ],
  "random_E_max": 0.3,
  "states": 3
}
```

Full collected evidence (including uncertainty, counts and limitations supplied by the evaluator):

```json
{
  "agents": [
    {
      "E": 0.821808510638298,
      "alpha": 0.25,
      "indices": [
        33,
        41,
        33,
        41,
        34,
        34,
        41,
        41,
        34,
        34,
        40,
        33,
        48,
        34,
        26,
        34,
        34,
        33,
        34,
        33,
        33,
        40,
        41,
        34,
        41,
        33,
        33,
        42,
        34,
        33,
        41,
        41,
        34,
        33,
        40,
        33,
        33,
        34,
        34,
        41
      ],
      "tied_indices": [
        [
          33
        ],
        [
          41
        ],
        [
          33
        ],
        [
          41
        ],
        [
          34
        ],
        [
          34
        ],
        [
          41
        ],
        [
          41
        ],
        [
          34
        ],
        [
          34
        ],
        [
          40
        ],
        [
          33
        ],
        [
          48
        ],
        [
          34
        ],
        [
          26
        ],
        [
          34
        ],
        [
          34
        ],
        [
          33
        ],
        [
          34
        ],
        [
          33
        ],
        [
          33
        ],
        [
          40
        ],
        [
          41
        ],
        [
          34
        ],
        [
          41
        ],
        [
          33
        ],
        [
          33
        ],
        [
          42
        ],
        [
          34
        ],
        [
          33
        ],
        [
          41
        ],
        [
          41
        ],
        [
          34
        ],
        [
          33
        ],
        [
          40
        ],
        [
          33
        ],
        [
          33
        ],
        [
          34
        ],
        [
          34
        ],
        [
          41
        ]
      ]
    },
    {
      "E": 0.8057259713701431,
      "alpha": 0.5,
      "indices": [
        32,
        40,
        23,
        48,
        34,
        35,
        41,
        41,
        28,
        18,
        46,
        22,
        58,
        35,
        18,
        26,
        28,
        25,
        42,
        23,
        13,
        46,
        41,
        42,
        41,
        33,
        32,
        54,
        34,
        24,
        42,
        53,
        27,
        25,
        52,
        33,
        32,
        26,
        34,
        53
      ],
      "tied_indices": [
        [
          32
        ],
        [
          40
        ],
        [
          23
        ],
        [
          48
        ],
        [
          34
        ],
        [
          35
        ],
        [
          41
        ],
        [
          41
        ],
        [
          28
        ],
        [
          18
        ],
        [
          46
        ],
        [
          22
        ],
        [
          58
        ],
        [
          35
        ],
        [
          18
        ],
        [
          26
        ],
        [
          28
        ],
        [
          25
        ],
        [
          42
        ],
        [
          23
        ],
        [
          13
        ],
        [
          46
        ],
        [
          41
        ],
        [
          42
        ],
        [
          41
        ],
        [
          33
        ],
        [
          32
        ],
        [
          54
        ],
        [
          34
        ],
        [
          24
        ],
        [
          42
        ],
        [
          53
        ],
        [
          27
        ],
        [
          25
        ],
        [
          52
        ],
        [
          33
        ],
        [
          32
        ],
        [
          26
        ],
        [
          34
        ],
        [
          53
        ]
      ]
    },
    {
      "E": 0.8067632850241546,
      "alpha": 0.75,
      "indices": [
        12,
        51,
        12,
        61,
        34,
        19,
        53,
        54,
        10,
        10,
        60,
        11,
        65,
        19,
        10,
        9,
        20,
        15,
        44,
        11,
        1,
        51,
        40,
        36,
        41,
        32,
        31,
        64,
        34,
        14,
        49,
        61,
        9,
        15,
        63,
        23,
        12,
        19,
        27,
        61
      ],
      "tied_indices": [
        [
          12
        ],
        [
          51
        ],
        [
          12
        ],
        [
          61
        ],
        [
          34
        ],
        [
          19
        ],
        [
          53
        ],
        [
          54
        ],
        [
          10
        ],
        [
          10
        ],
        [
          60
        ],
        [
          11
        ],
        [
          65
        ],
        [
          19
        ],
        [
          10
        ],
        [
          9
        ],
        [
          20
        ],
        [
          15
        ],
        [
          44
        ],
        [
          11
        ],
        [
          1
        ],
        [
          51
        ],
        [
          40
        ],
        [
          36
        ],
        [
          41
        ],
        [
          32
        ],
        [
          31
        ],
        [
          64
        ],
        [
          34
        ],
        [
          14
        ],
        [
          49
        ],
        [
          61
        ],
        [
          9
        ],
        [
          15
        ],
        [
          63
        ],
        [
          23
        ],
        [
          12
        ],
        [
          19
        ],
        [
          27
        ],
        [
          61
        ]
      ]
    },
    {
      "E": 1.0,
      "alpha": 1.0,
      "indices": [
        0,
        65,
        0,
        65,
        10,
        10,
        65,
        65,
        10,
        10,
        65,
        0,
        65,
        10,
        10,
        10,
        10,
        0,
        10,
        0,
        0,
        65,
        65,
        10,
        65,
        0,
        0,
        65,
        10,
        0,
        65,
        65,
        10,
        0,
        65,
        0,
        0,
        10,
        10,
        65
      ],
      "tied_indices": [
        [
          0
        ],
        [
          65
        ],
        [
          0
        ],
        [
          65
        ],
        [
          10
        ],
        [
          10
        ],
        [
          65
        ],
        [
          65
        ],
        [
          10
        ],
        [
          10
        ],
        [
          65
        ],
        [
          0
        ],
        [
          65
        ],
        [
          10
        ],
        [
          10
        ],
        [
          10
        ],
        [
          10
        ],
        [
          0
        ],
        [
          10
        ],
        [
          0
        ],
        [
          0
        ],
        [
          65
        ],
        [
          65
        ],
        [
          10
        ],
        [
          65
        ],
        [
          0
        ],
        [
          0
        ],
        [
          65
        ],
        [
          10
        ],
        [
          0
        ],
        [
          65
        ],
        [
          65
        ],
        [
          10
        ],
        [
          0
        ],
        [
          65
        ],
        [
          0
        ],
        [
          0
        ],
        [
          10
        ],
        [
          10
        ],
        [
          65
        ]
      ]
    }
  ],
  "complete_synthetic_acceptance": false,
  "dataset": [
    "seu",
    "seu-dataset-000",
    0,
    "canonical",
    "canonical",
    "forward"
  ],
  "design_manifest_sha256": "aaff5a0e56d0262b240dd627647db728b89df9eebc0757376906f310ce1bc713",
  "kind": "partial_actual_design_synthetic_diagnostic",
  "policy_sha256": "d46935dbcbe598f1687807727002d48e2db3c0648b2b563739610c289378662b",
  "rows_sha256": "5f4700e162776b4aec51c572e06c5ad2bba1ee9e000c3f7b8fcc40a1f42ca35e",
  "scorer_sha256": "464bf7eb334e4075255bb1333c1acbfe6a62b958b305aa5ec98187d9c65626ec"
}
```

## Continuation

For NO-GO: record human resolution of the identified stop; revalidate applicable evidence and policy transitions. A resolution alone is not a scientific PASS. Missing held-out receipts never authorize replay.

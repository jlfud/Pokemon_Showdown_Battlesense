# Local dataset

The Phase 1 dataset is generated locally and intentionally excluded from Git.

## Raw data

- File: `data/raw/gen8ou_battles.jsonl`
- Lines: 10,000, but only **4,796 unique replay IDs**. The source dataset repeats
  some replays verbatim (4,384 appear twice, 410 three times);
  `prepare_dataset` keeps one copy of each.
- Format: `gen8ou`
- Dataset rating field: 1200 through 1800 inclusive
- Size: 108,276,034 bytes
- SHA-256: `ed747190e410b2771378ba6ad134e0fc3348bb7693217cdfe4df89994b79e6e0`

Regenerate or resume it with:

```bash
python -m src.download_data_v2 --target-count 10000
```

The downloader uses Parquet predicate pushdown and de-duplicates replay IDs when
resuming. Do not force-add the JSONL file to Git.

A larger download of 50,000 unique battles (the 4,796 above plus 45,204 new) is
in `data/raw_50k/`, also ignored by Git:

```bash
python -m src.download_data_v2 --target-count 50000 --output-dir data/raw_50k
```

If the download stalls without saving anything, log in to Hugging Face
(`python -m huggingface_hub.cli.hf auth login`); unauthenticated requests are
rate-limited.

## Processed data

Run:

```bash
python -m src.data.prepare_dataset
```

This produces deterministic battle-level splits under `data/processed/`:

| Split | Battles | Action examples |
| --- | ---: | ---: |
| Train | 3,309 | 166,561 |
| Validation | 730 | 36,870 |
| Test | 757 | 39,013 |

Repeated replay IDs are skipped (5,204 in the current raw file; see
`duplicate_battles_skipped` in `data/processed/metadata.json`). There is no
battle-ID overlap between splits. Each example represents the state
at the start of a turn and one player's voluntary move or switch. Forced
replacements and switches caused by pivot moves are not labels. Phase 2 examples
also include `team_species`, `opponent_team_species`, and `available_switches`;
the last field excludes the active and fainted Pokemon and is used to mask
illegal switch predictions.

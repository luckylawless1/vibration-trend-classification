[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/luckylawless1/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/luckylawless1/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).

`main.py` reads an irregularly sampled vibration series (a UTF-8 JSON line with
`timestamps` and `values` arrays) from a `.in` file in `MAKEFUN_INPUT_DIR`
(default `/input`) and writes a JSON line with `label` and `onset_time` to the
matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default `/output`).

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`. For a change, `onset_time` estimates when the baseline
first departed; otherwise it is `null`.

Python 3.13, standard library only.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

## License

MIT — see [LICENSE](LICENSE).

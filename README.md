# Vibration Trend Classification and Onset Estimation

`main.py` (Python 3.13, standard library only) classifies an irregularly
sampled vibration series and estimates the start of any lasting or temporary
change. It reads each `.in` file in `MAKEFUN_INPUT_DIR` and writes the
matching `.out` file in `MAKEFUN_OUTPUT_DIR`.

Method: log-values, glitch-drop, floor detection, rules A/B, onset candidates
(generator marker pair, then an SSE scan walked back to the departure point),
time-window features, and change/shape tests with rule-C tail handling.

Entry for the make.fun bounty
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`.

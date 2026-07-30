# EML Parser Optimization Report

Generated: 2026-07-30 09:52:07

## Summary

| | Score |
|---|---|
| **Baseline** | 90.5/100 |
| **Final** | 90.5/100 |
| **Improvement** | +0.0 points |
| **Target threshold** | 95.0 |
| **Target reached** | ❌ No |

## Applied Strategies

- `subject_body_recovery`

## Iteration History

| Iter | Strategy | Score | Accepted |
|---:|---|---:|:---:|
| 0 | `baseline` | 90.5 | ✅ |
| 2 | `subject_body_recovery` | 90.5 | ✅ |
| 4 | `chardet_body_encoding [FAILED]` | 90.5 | ❌ |

## Final Field Fill Rates

| Field | Fill Rate | Score (pts) |
|---|---:|---:|
| `from_email` | ⬜⬜⬜⬜⬜⬜⬜⬜⬜⬜ 0.0% | 0.0/5 |
| `to_nonempty` | 🟩🟩🟩🟩🟩🟩🟩🟩🟩⬜ 96.3% | 14.4/15 |
| `subject_nonempty` | 🟩🟩🟩🟩🟩🟩⬜⬜⬜⬜ 68.7% | 5.5/8 |
| `date_epoch` | 🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩 100.0% | 15.0/15 |
| `date_iso` | 🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩 100.0% | 5.0/5 |
| `message_id` | 🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩 100.0% | 8.0/8 |
| `x_zlid` | 🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩 100.0% | 8.0/8 |
| `x_folder` | 🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩 100.0% | 4.0/4 |
| `body_nonempty` | 🟩🟩🟩🟩🟩🟩🟩🟩🟩⬜ 94.7% | 26.5/28 |
| `no_exception` | 🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩 100.0% | 4.0/4 |

## Recommendations

_See `latest_score.json` for field-level improvement suggestions._
# Hit-Window Manifest Quality Report

## Summary

- Manifest samples: 2957
- Source annotation samples: 2957
- Videos in manifest: 104
- Missing source files: 0
- Invalid frame-index rows: 0
- Train-ready shape check: each row should have target_len=48

## Label Counts

| label | label_name | count |
| --- | --- | --- |
| 0 | backhand-block | 440 |
| 1 | backhand-flick | 384 |
| 2 | backhand-topspin | 400 |
| 3 | forehand-drive | 420 |
| 4 | forehand-flick | 433 |
| 5 | forehand-lob | 438 |
| 6 | forehand-topspin | 442 |

## FPS Counts

| fps | count |
| --- | --- |
| 25.00 | 119 |
| 26.05 | 40 |
| 26.78 | 13 |
| 29.00 | 21 |
| 29.97 | 143 |
| 29.98 | 12 |
| 29.99 | 369 |
| 30.00 | 2086 |
| 59.00 | 23 |
| 59.94 | 8 |
| 60.00 | 123 |

## Quality Flags

| flag | count |
| --- | --- |
| boundary_clipped | 22 |
| nearby_hit_overlap | 131 |

## Skeleton Sequence Scan

- Empty skeleton sequences: 4

| video_id | segment_id | label_name |
| --- | --- | --- |
| 041 | 041_0006 | backhand-block |
| 041 | 041_0009 | backhand-block |
| 041 | 041_0010 | backhand-block |
| 096 | 096_0037 | forehand-flick |

# Debugging

## Duplicate Face Counts

When one person is counted twice, the deduplicator failed to match a new detection to an existing known face. Use the diagnostic log to see why.

### Enable diagnostic logging

```bash
export DEBUG_DEDUP_LOG=./debug-dedup.log
uv run python main.py run --mode web   # or --mode standalone
```

Start a session, reproduce the duplicate (one person in frame), then stop. Inspect the log file.

### Log events

| Event | Meaning |
|-------|---------|
| `matched_known` | Face matched an existing confirmed person; no count change |
| `matched_provisional` | Face matched a provisional; may promote to confirmed |
| `promoted_provisional` | Provisional reached 3+ detections → count +1 |
| `added_new_direct` | Face classified as clearly new → count +1 |
| `new_no_prior` | First face ever; no prior known/provisional |
| `new_below_reject` | Similarity to all faces < 0.20 → confident new |
| `uncertain` | Similarity between 0.20 and 0.35; added to provisional buffer |

### Interpreting a duplicate

A duplicate occurs when the same person produces encodings that **don't match** the known face (similarity < 0.35) and are instead treated as new or uncertain.

Look for `uncertain` entries with `best_known_sim` in the 0.20–0.35 range. That means the face was close to a known person but below the match threshold.

**Example:** `uncertain` with `best_known_sim: 0.32` → same person, but threshold 0.35 rejected the match.

### Fix: lower `match_threshold`

Edit `config/default.yaml`:

```yaml
matching:
  match_threshold: 0.30   # was 0.35; lower = more permissive matching
  rejection_threshold: 0.20
```

If `best_known_sim` values cluster around 0.28–0.34, try `match_threshold: 0.27`.

### Tuning guide

| Symptom | Change |
|---------|--------|
| Same person double-counted | Lower `match_threshold` (e.g. 0.30) |
| Different people merged into one | Raise `match_threshold` (e.g. 0.40) |
| Count too low | Lower `provisional_min_detections` to 2 |
| Spurious +1 counts | Raise `provisional_min_detections` to 4 |

### Verbose logger

For more detail in the console:

```bash
LOG_LEVEL=DEBUG uv run python main.py run --mode standalone
```

Look for lines like: `Uncertain face. Best similarity: 0.2847 (match=0.35, reject=0.20)`.

## Camera Discovery

If cameras are not found on macOS:

1. Run `tccutil reset Camera` to reset permissions
2. Re-run `uv run python main.py list-cameras` from Terminal.app
3. Grant access when prompted
4. Check System Settings → Privacy & Security → Camera

Run the discovery script directly for troubleshooting:

```bash
uv run python camera/discovery.py
```

# Data Directory

This directory stores replay buffer persistence artifacts and local research datasets.

## Artifacts

- `replay_buffer.json`: Serialized JSON array containing verified historical samples retained in the replay buffer.
  - Only verified samples are saved.
  - Contains URLs, labels, feature vectors, window IDs, and optional transformation metadata.
  - Automatically deduplicated and bounded by `config.replay_buffer_capacity`.

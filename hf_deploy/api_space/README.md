---
title: News Popularity API
emoji: ⚡
colorFrom: yellow
colorTo: pink
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
---

# News Popularity API

Gradio API Space (ZeroGPU-ready, no Dockerfile) that loads the trained scikit-learn bundle from [`HanzuRana/news-popularity-models`](https://huggingface.co/HanzuRana/news-popularity-models) and exposes prediction endpoints for the [3D Website Space (`HanzuRana/news-popularity-3d`)](https://huggingface.co/spaces/HanzuRana/news-popularity-3d).

**Group members:** Muhammad Hanzala Rana (24108174) · Muhammad Yawar Abbas (24108288)

## Endpoints
- `/predict` — Takes the 16 structured article inputs and returns verdict, model probabilities, what-if suggestions, and 3D PCA coordinates (`xyz`).
- `/predict_raw` — Takes a JSON string with any subset of the 58 raw UCI dataset features (missing features default to the training median).

## Python Client Example

```python
from gradio_client import Client

client = Client("HanzuRana/News_popularity")
result = client.predict(
    '{"num_imgs": 6, "num_videos": 1, "data_channel_is_tech": 1, "kw_avg_avg": 4200}',
    api_name="/predict_raw",
)
print(result)
```

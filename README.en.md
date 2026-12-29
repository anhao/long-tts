# long-tts

[中文](README.md) · v1.0.0

Offline Mandarin speech synthesis for phones, desktops and browsers. One voice, eight speaking styles and 24 kHz mono output.

## Listen

**你回来啦，先坐下歇一会儿吧。**

<video controls src="https://raw.githubusercontent.com/anhao/long-tts/main/samples/FP16-mixed.mp4" width="640" height="112" preload="metadata"></video>

**去机场需要在哪里换车？**

<video controls src="https://raw.githubusercontent.com/anhao/long-tts/main/samples/airport.mp4" width="640" height="112" preload="metadata"></video>

**请不要取消订单，把时间改到明天下午三点半。**

<video controls src="https://raw.githubusercontent.com/anhao/long-tts/main/samples/nova15.mp4" width="640" height="112" preload="metadata"></video>

## Quick start

**Browser**　[Download the offline HTML](https://github.com/anhao/long-tts/releases/download/v1.0.0/long-tts.html), open it in Chrome and enter a short Mandarin sentence to generate a WAV. The model is included.

**Python**　Place [FP16.pt](https://github.com/anhao/long-tts/releases/download/v1.0.0/FP16.pt) next to `render.py` and run the commands below from the repository root. [Other precision options](https://github.com/anhao/long-tts/releases/tag/v1.0.0)

```sh
python -m pip install -r requirements.txt
python render.py '[bright]你回来啦，[gentle]先坐下歇一会儿吧。' --model FP16.pt --out welcome.wav
```

This reproduces the first clip. The greeting starts bright and softens after the comma.

## Performance

| Test environment | Median synthesis time per sentence | Speed vs. real time |
|---|---:|---:|
| Mac M5 · native, 4 threads | 25.1 ms | 93.9× |
| Huawei nova 15 · native, 4 threads | 45.0 ms | 55.9× |
| Mac M5 · Chrome, 1 thread | 149.7 ms | 16.6× |

We repeated the same five Mandarin sentences on each platform. Timings exclude model loading and playback. [Measurements](bench/platforms.csv)

[Model card](MODEL_CARD.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

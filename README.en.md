# long-tts

[中文](README.md) · [Listen online](https://anhao.github.io/long-tts/) · [Hugging Face](https://huggingface.co/Alone88/long-tts) · [v1.0.0](https://github.com/anhao/long-tts/releases/tag/v1.0.0)

Offline Mandarin speech synthesis for phones, desktops and browsers. One voice, eight speaking styles and 24 kHz mono output.

## Downloads

[FP32.pt](https://github.com/anhao/long-tts/releases/download/v1.0.0/FP32.pt) 34.81 MB · [FP16.pt](https://github.com/anhao/long-tts/releases/download/v1.0.0/FP16.pt) 17.45 MB · [INT8.pt](https://github.com/anhao/long-tts/releases/download/v1.0.0/INT8.pt) 8.98 MB · [INT4.pt](https://github.com/anhao/long-tts/releases/download/v1.0.0/INT4.pt) 5.06 MB

For Python, pick one checkpoint. We recommend **FP16**. The offline player includes the model and dictionary.

[Offline player](https://github.com/anhao/long-tts/releases/download/v1.0.0/long-tts.html) · [Checksums](SHA256SUMS) · [All files](https://github.com/anhao/long-tts/releases/tag/v1.0.0)

## Listen

**你回来啦，先坐下歇一会儿吧。**

[▶ Listen](https://anhao.github.io/long-tts/#welcome) · [Download WAV · 2.51 s](https://raw.githubusercontent.com/anhao/long-tts/main/samples/FP16-mixed.wav)

**去机场需要在哪里换车？**

[▶ Listen](https://anhao.github.io/long-tts/#airport) · [Download WAV · 1.93 s](https://raw.githubusercontent.com/anhao/long-tts/main/samples/airport.wav)

**请不要取消订单，把时间改到明天下午三点半。**

[▶ Listen](https://anhao.github.io/long-tts/#order) · [Download WAV · 3.73 s](https://raw.githubusercontent.com/anhao/long-tts/main/samples/nova15.wav)

## Quick start

**Browser**　[Download the offline HTML](https://github.com/anhao/long-tts/releases/download/v1.0.0/long-tts.html), open it in Chrome and enter a short Mandarin sentence to generate a WAV. The model is included.

**Python**　Place [FP16.pt](https://github.com/anhao/long-tts/releases/download/v1.0.0/FP16.pt) next to `render.py` and run the commands below from the repository root.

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

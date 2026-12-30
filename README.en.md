# long-tts

[中文](README.md) · [Listen online](https://anhao.github.io/long-tts/) · [Hugging Face](https://huggingface.co/Alone88/long-tts) · [v1.0.1](https://github.com/anhao/long-tts/releases/tag/v1.0.1)

Offline Mandarin speech synthesis for phones, desktops and browsers. One voice, eight speaking styles and 24 kHz mono output.

## Downloads

| Platform | Files |
| --- | --- |
| Mobile · ARM64 | [HarmonyOS](https://github.com/anhao/long-tts/releases/download/v1.0.1/long-tts-harmonyos-arm64.zip) · [Android](https://github.com/anhao/long-tts/releases/download/v1.0.1/long-tts-android-arm64.aar) · [iOS](https://github.com/anhao/long-tts/releases/download/v1.0.1/long-tts-ios-arm64.zip) and [one .bin model](mobile/README.md) |
| Browser | [Offline HTML](https://github.com/anhao/long-tts/releases/download/v1.0.1/long-tts.html) with the model and dictionary built in |
| Python | [FP16.pt](https://github.com/anhao/long-tts/releases/download/v1.0.1/FP16.pt) · [FP32.pt](https://github.com/anhao/long-tts/releases/download/v1.0.1/FP32.pt) · [INT8.pt](https://github.com/anhao/long-tts/releases/download/v1.0.1/INT8.pt) · [INT4.pt](https://github.com/anhao/long-tts/releases/download/v1.0.1/INT4.pt) |

Pick one mobile SDK and one model. Start with [FP16 · 18.02 MB](https://github.com/anhao/long-tts/releases/download/v1.0.1/long-tts-FP16.bin). [Integration guide](mobile/README.md) · [All files](https://github.com/anhao/long-tts/releases/tag/v1.0.1) · [Checksums](SHA256SUMS)

## Listen

**你回来啦，先坐下歇一会儿吧。**

[▶ Listen](https://anhao.github.io/long-tts/#welcome) · [Download WAV · 2.51 s](https://raw.githubusercontent.com/anhao/long-tts/main/samples/FP16-mixed.wav)

**去机场需要在哪里换车？**

[▶ Listen](https://anhao.github.io/long-tts/#airport) · [Download WAV · 1.93 s](https://raw.githubusercontent.com/anhao/long-tts/main/samples/airport.wav)

**请不要取消订单，把时间改到明天下午三点半。**

[▶ Listen](https://anhao.github.io/long-tts/#order) · [Download WAV · 3.73 s](https://raw.githubusercontent.com/anhao/long-tts/main/samples/nova15.wav)

## Quick start

**Browser**　[Download the offline HTML](https://github.com/anhao/long-tts/releases/download/v1.0.1/long-tts.html), open it in Chrome and enter a short Mandarin sentence to generate a WAV. The model is included.

**Python**　Place [FP16.pt](https://github.com/anhao/long-tts/releases/download/v1.0.1/FP16.pt) next to `render.py` and run the commands below from the repository root.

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

We repeated the same five Mandarin sentences on each platform. Timings exclude model loading and playback. The native numbers are for the original FP16 implementation. The new SDKs were cross-compiled without runtime testing. [Measurements](bench/platforms.csv)

[Model card](MODEL_CARD.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

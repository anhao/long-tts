# long-tts

[English](README.en.md) · [在线试听](https://anhao.github.io/long-tts/) · [Hugging Face](https://huggingface.co/Alone88/long-tts) · [v1.0.1](https://github.com/anhao/long-tts/releases/tag/v1.0.1)

在手机、电脑和浏览器上离线合成普通话。一个音色，八种语气，输出 24 kHz 单声道语音。

## 下载

| 使用方式 | 下载文件 |
| --- | --- |
| 手机 App · ARM64 | [HarmonyOS](https://github.com/anhao/long-tts/releases/download/v1.0.1/long-tts-harmonyos-arm64.zip) · [Android](https://github.com/anhao/long-tts/releases/download/v1.0.1/long-tts-android-arm64.aar) · [iOS](https://github.com/anhao/long-tts/releases/download/v1.0.1/long-tts-ios-arm64.zip)，另选[一份 .bin 模型](mobile/README.md) |
| 浏览器 | [离线网页版](https://github.com/anhao/long-tts/releases/download/v1.0.1/long-tts.html)，内嵌模型和词典 |
| Python | [FP16.pt](https://github.com/anhao/long-tts/releases/download/v1.0.1/FP16.pt) 17.45 MB · [FP32.pt](https://github.com/anhao/long-tts/releases/download/v1.0.1/FP32.pt) 34.81 MB · [INT8.pt](https://github.com/anhao/long-tts/releases/download/v1.0.1/INT8.pt) 8.98 MB · [INT4.pt](https://github.com/anhao/long-tts/releases/download/v1.0.1/INT4.pt) 5.06 MB |

开发手机 App 时，下载对应平台的 SDK 和 [FP16 模型（18.02 MB）](https://github.com/anhao/long-tts/releases/download/v1.0.1/long-tts-FP16.bin) 即可。也可选 INT4（5.89 MB）、INT8（9.71 MB）或 FP32（34.89 MB）。[接入示例](mobile/README.md) · [全部文件](https://github.com/anhao/long-tts/releases/tag/v1.0.1) · [校验值](SHA256SUMS)

## 试听

**你回来啦，先坐下歇一会儿吧。**

[▶ 试听](https://anhao.github.io/long-tts/#welcome) · [下载 WAV · 2.51 s](https://raw.githubusercontent.com/anhao/long-tts/main/samples/FP16-mixed.wav)

**去机场需要在哪里换车？**

[▶ 试听](https://anhao.github.io/long-tts/#airport) · [下载 WAV · 1.93 s](https://raw.githubusercontent.com/anhao/long-tts/main/samples/airport.wav)

**请不要取消订单，把时间改到明天下午三点半。**

[▶ 试听](https://anhao.github.io/long-tts/#order) · [下载 WAV · 3.73 s](https://raw.githubusercontent.com/anhao/long-tts/main/samples/nova15.wav)

## 快速开始

**浏览器**　[下载离线网页版](https://github.com/anhao/long-tts/releases/download/v1.0.1/long-tts.html)，用 Chrome 打开，输入中文短句即可生成并保存 WAV。模型已内嵌。

**Python**　下载 [FP16.pt](https://github.com/anhao/long-tts/releases/download/v1.0.1/FP16.pt) 放到 `render.py` 旁，在仓库根目录运行以下命令。

```sh
python -m pip install -r requirements.txt
python render.py '[bright]你回来啦，[gentle]先坐下歇一会儿吧。' --model FP16.pt --out welcome.wav
```

这条命令会生成第一条样音。逗号前用明快的语气打招呼，逗号后转为轻柔。

## 性能

| 测试环境 | 整句合成中位数 | 实时倍速 |
|---|---:|---:|
| Mac M5 · 原生 4 线程 | 25.1 ms | 93.9× |
| 华为 nova 15 · 原生 4 线程 | 45.0 ms | 55.9× |
| Mac M5 · Chrome 单线程 | 149.7 ms | 16.6× |

用相同的 5 句中文重复测试，计时不含模型加载和播放。原生数据来自此前的 FP16 实现，本次新增的 SDK 未做运行测试。[查看测量记录](bench/platforms.csv)

[模型卡](MODEL_CARD.md) · [第三方许可](THIRD_PARTY_NOTICES.md)

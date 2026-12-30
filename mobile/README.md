# long-tts 1.0 · 手机端

下载一个平台包，再选一份模型。三端共用相同的 `.bin`，已含普通话词典。首次接入建议用 **long-tts-FP16.bin**。不需要 Python、GPU 或联网服务。

| 平台包 | 架构 | 接入 |
| --- | --- | --- |
| [HarmonyOS](https://github.com/anhao/long-tts/releases/download/v1.0.1/long-tts-harmonyos-arm64.zip) | arm64-v8a，API 12 构建 | [动态库和 ArkTS 示例](harmonyos/) |
| [Android](https://github.com/anhao/long-tts/releases/download/v1.0.1/long-tts-android-arm64.aar) | arm64-v8a，minSdk 21 | [AAR 和 Java 示例](android/) |
| [iOS](https://github.com/anhao/long-tts/releases/download/v1.0.1/long-tts-ios-arm64.zip) | iOS 15+，真机和模拟器 arm64 | [静态 XCFramework 和 Swift 示例](ios/) |

| 模型文件 | 大小 | 存储方式 |
| --- | ---: | --- |
| [long-tts-FP16.bin](https://github.com/anhao/long-tts/releases/download/v1.0.1/long-tts-FP16.bin) | 18.02 MB | 推荐，兼容原版手机模型 |
| [long-tts-INT8.bin](https://github.com/anhao/long-tts/releases/download/v1.0.1/long-tts-INT8.bin) | 9.71 MB | 分组量化，每组 128 个权重 |
| [long-tts-INT4.bin](https://github.com/anhao/long-tts/releases/download/v1.0.1/long-tts-INT4.bin) | 5.89 MB | 分组量化，每组 32 个权重 |
| [long-tts-FP32.bin](https://github.com/anhao/long-tts/releases/download/v1.0.1/long-tts-FP32.bin) | 34.89 MB | 保留 FP32 矩阵 |

`.bin` 是 long-tts 的专用格式。SDK 根据文件头识别精度。INT8、INT4 保留原有分组编码和比例系数，加载时将主要矩阵展开为 FP16，部分小张量保留浮点。文件大小不代表运行内存。

## 使用约定

- 传入本地模型文件路径和一句中文。建议每句 60 字以内，UTF-8 最多 512 字节。长段落请分句调用。
- 返回单声道、24 kHz、有符号 16 位小端 PCM。App 负责播放。
- 语气编号依次为 0 平述、1 交谈、2 轻柔、3 询问、4 明快、5 清晰播报、6 关切、7 提醒。
- C 接口见 [long_tts.h](include/long_tts.h)。载入模型后可复用实例，自行选择 1–4 个线程。

本次发布提供交叉编译产物，未对新版 SDK 做运行测试。先前的手机性能数据来自原有 FP16 实现。

## 自行转换

已有 `.bin` 可跳过。使用仓库根目录的 Python 依赖，指定一个原始 `.pt` 和目标路径，转换器自动沿用输入精度。导出在电脑 CPU 上完成。

```sh
python -m pip install -r requirements.txt
python mobile/export.py FP16.pt long-tts-FP16.bin
python mobile/export.py FP32.pt long-tts-FP32.bin
python mobile/export.py INT8.pt long-tts-INT8.bin
python mobile/export.py INT4.pt long-tts-INT4.bin
```

The three ARM64 SDKs share the same model files. Choose one platform package and one `.bin` (FP16 recommended). The SDK returns mono PCM16 at 24 kHz. INT4/8 refer to storage. The CPU loader expands grouped weights to FP16. This release was cross-compiled without runtime testing.

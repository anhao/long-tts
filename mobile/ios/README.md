# iOS 接入

`LongTTS.xcframework` 是未签名的静态库，支持 iOS 15 及以上的 arm64 真机和 Apple 芯片 Mac 上的 arm64 模拟器。模型单独提供。

## 构建

已下载 XCFramework 可跳过此步。自行构建时需要 macOS、Xcode 和 iOS SDK。在仓库根目录执行以下命令，输出目录中不能已有同名包。

```sh
sh mobile/ios/build.sh build/ios
```

## 在 Xcode 中使用

1. 将 `LongTTS.xcframework` 加入 App Target 的 **Frameworks, Libraries, and Embedded Content**，选择 **Do Not Embed**。使用上面的命令构建时，文件位于 `build/ios/`。
2. 在 **Other Linker Flags** 中保留 `$(inherited)` 并添加 `-lc++ -lz`，或在 **Link Binary With Libraries** 中添加 `libc++.tbd` 和 `libz.tbd`。
3. 把端侧模型 `long-tts-FP16.bin` 加入 **Copy Bundle Resources**，再将 [Example.swift](Example.swift) 加入 App Target。模型已含词典。切换 FP32、INT8 或 INT4 时，同步修改示例中的资源名。
4. 在后台线程调用示例函数。输入为中文短句，UTF-8 最多 512 字节，建议每句 60 字以内。语气取 0 到 7，线程数取 1 到 4。

```swift
let pcm = try synthesize("你回来啦，先坐下歇一会儿吧。", style: 0, threads: 2)
let seconds = Double(pcm.count) / 24_000
```

返回的 `[Int16]` 是 24 kHz 单声道 PCM，长度按采样点计，无 WAV 文件头。示例每次调用都加载并关闭模型。连续合成多句时可在串行队列中复用同一个引擎，逐句释放 PCM，最后关闭引擎。公开接口见 [long_tts.h](../include/long_tts.h)。

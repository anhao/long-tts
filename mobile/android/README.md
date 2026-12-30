# Android 接入

支持 Android 5.0（API 21）及以上的 `arm64-v8a` 设备。将 `long-tts-android-arm64.aar` 放进 `app/libs/`，在应用模块的 `build.gradle.kts` 中添加依赖。

```kotlin
dependencies {
    implementation(files("libs/long-tts-android-arm64.aar"))
}
```

AAR 包含 Java 接口和 `liblongtts.so`。单独下载一个移动端模型，例如 `long-tts-FP16.bin`，保存到应用的 `filesDir`。传入可读的文件路径。若随应用放入 assets，请先复制到 `filesDir`。

在工作线程上加载和合成。可复用同一实例，调用会依次执行。

```java
import io.github.anhao.longtts.LongTts;
import java.io.File;

// 在 Activity 中调用
File model = new File(getFilesDir(), "long-tts-FP16.bin");
try (LongTts tts = new LongTts(model.getAbsolutePath(), 4)) {
    short[] pcm = tts.synthesize("你回来啦，先坐下歇一会儿吧。", 2);
    // 可交给 AudioTrack 播放，采样率为 LongTts.SAMPLE_RATE。
}
```

- 线程数为 1–4。每次传入一句中文，建议 60 字以内，UTF-8 编码上限为 512 字节。
- 语气依次为 0 平述、1 交谈、2 轻柔、3 询问、4 明快、5 清晰播报、6 关切、7 提醒。
- 返回 24 kHz 单声道有符号 PCM16 数组，无 WAV 文件头。用完调用 `close()`，上例会自动关闭。

## 从源码打包

准备 JDK 17、CMake、Ninja 和 Android NDK r28。在仓库根目录运行以下命令，无需 Gradle。

```sh
export ANDROID_NDK_HOME=/path/to/android-ndk
bash mobile/android/build-aar.sh dist/long-tts-android-arm64.aar
```

第一个参数为输出文件，可选的第二个参数指定 `mobile` 源码目录。

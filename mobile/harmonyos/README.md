# HarmonyOS · arm64-v8a

1. 将 `liblongtts.so` 放进 `entry/libs/arm64-v8a/`，将整个 `types/liblongtts` 目录复制到 `entry/src/main/cpp/types/` 下。
2. 在 `entry/oh-package.json5` 的 `dependencies` 中加入 `"liblongtts.so": "file:./src/main/cpp/types/liblongtts"`，在 DevEco Studio 同步依赖。
3. 把单独下载的 `long-tts-FP16.bin` 放到 `entry/src/main/resources/rawfile/`。将 [LongTts.ets](example/LongTts.ets) 复制到应用的 `ets` 目录，在 UIAbility 的异步方法中调用 `await example(this.context)`。示例首次使用时将模型复制到应用沙箱。若已有沙箱文件，可直接传入其绝对路径。

```ts
import longtts from 'liblongtts.so';

async function speak(path: string): Promise<ArrayBuffer> {
  return longtts.synthesize(path, '去机场需要在哪里换车？', 3, 4);
}
```

- `synthesize(path, text, style, threads)` 异步返回 24 kHz、单声道、16 位小端有符号 PCM，未加 WAV 文件头。失败时 Promise 拒绝。
- 每句最多 512 个 UTF-8 字节，建议 60 字以内。语气 0–7 依次为平述、交谈、轻柔、询问、明快、清晰播报、关切、提醒。线程数取 1–4 的整数。
- 逐句 `await` 可保证顺序。进程只缓存一个模型，路径或线程数改变时重载。所有合成结束后调用 `await longtts.release()`，已返回的 PCM 仍可使用。原路径替换模型前也要先释放，并更新沙箱文件。

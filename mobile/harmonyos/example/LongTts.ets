import { common } from '@kit.AbilityKit';
import { fileIo as fs } from '@kit.CoreFileKit';
import longtts from 'liblongtts.so';

// 首次使用时调用一次，等待安装完成再开始合成。
export async function prepareModel(context: common.UIAbilityContext): Promise<string> {
  const name = 'long-tts-FP16.bin';
  const path = context.filesDir + '/' + name;
  if (await fs.access(path)) {
    return path;
  }
  const data = await context.resourceManager.getRawFileContent(name);
  const temp = path + '.tmp';
  const file = await fs.open(temp, fs.OpenMode.CREATE | fs.OpenMode.WRITE_ONLY | fs.OpenMode.TRUNC);
  try {
    const bytes = data.byteOffset === 0 && data.byteLength === data.buffer.byteLength
      ? data.buffer : data.slice().buffer;
    if (await fs.write(file.fd, bytes) !== data.byteLength) {
      throw new Error('模型文件写入不完整');
    }
  } finally {
    await fs.close(file);
  }
  await fs.rename(temp, path);
  return path;
}

export async function example(context: common.UIAbilityContext): Promise<ArrayBuffer> {
  const path = await prepareModel(context);
  try {
    return await longtts.synthesize(path, '你回来啦，先坐下歇一会儿吧。', 2, 4);
  } finally {
    await longtts.release();
  }
}

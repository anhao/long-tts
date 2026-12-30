# long-tts

`v1.0.0`

## 训练数据与音色来源

long-tts 是一款独立训练的单音色普通话语音合成模型。我们使用 [Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) 的 Serena 预设音色生成约 50 小时中文合成语音，并将其划分为训练、验证和测试集。本模型从随机初始化开始训练，没有加载千问的预训练权重。推理时无需运行千问。

部分网络和训练损失代码改编自 [Chibi-TTS](https://github.com/simulacra-inc/chibi-tts)，改动说明见 NOTICE。项目独立开发，与千问团队无官方隶属或背书关系。此处的名称仅用于说明技术和数据来源。

## Training data and voice provenance

long-tts is an independently trained, single-voice Mandarin speech synthesizer. We generated approximately 50 hours of Mandarin speech using the Serena preset in [Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) and split the corpus into training, validation, and test sets. It was trained from random initialization. It uses no pretrained Qwen weights and does not require Qwen at inference time.

Parts of the network and training loss code were adapted from [Chibi-TTS](https://github.com/simulacra-inc/chibi-tts). See NOTICE for details. This is an independent project, unaffiliated with and not endorsed by the Qwen team.

## 数据划分与验证 / Data split and evaluation

| Split | Utterances |
|---|---:|
| 训练 / Train | 72,110 |
| 验证 / Validation | 561 |
| 测试 / Test | 562 |

从零训练 100,000 步。对测试集上的合成语音使用 Paraformer 中文回读，6,729 字中有 116 次编辑，字错误率为 1.72%。该指标衡量可懂度的一部分，不能代替自然度或音色偏好测试。

The model was trained for 100,000 steps. Paraformer transcription of synthesized test audio yielded 116 edits across 6,729 characters (1.72% CER). This is a measure of transcription accuracy, not a listener preference score.

## 推理文件 / Inference files

| File | Size (MB) | Format |
|---|---:|---|
| FP32.pt | 34.81 | FP32 |
| FP16.pt | 17.45 | FP16 |
| INT8.pt | 8.98 | Grouped INT8 + FP16 |
| INT4.pt | 5.06 | Grouped INT4 + FP16 |

Python 推理统一使用 FP32。量化文件的大小是存储占用。独立网页内嵌 18.02 MB 的端侧模型与词典，每次选择一种语气。
Python expands weights to FP32 for inference. Sizes refer to storage. The offline HTML includes a separate 18.02 MB model with a Mandarin dictionary and supports one style per request.

## Mobile SDK · 1.0.1

[手机端下载与接入](mobile/README.md) · [Mobile models and SDKs](mobile/README.md)

模型沿用 1.0 的同一组权重。移动端模型含发音词典，四档大小分别为 FP32 34.89 MB、FP16 18.02 MB、INT8 9.71 MB、INT4 5.89 MB。INT8 和 INT4 在加载时将主要矩阵展开为 FP16。

The mobile files contain the dictionary and use the same 1.0 weights. The loader expands the main INT8 and INT4 matrices to FP16 at load time.

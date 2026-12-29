# long-tts · WebAssembly

[Download the offline page](https://github.com/anhao/long-tts/releases/download/v1.0.0/long-tts.html) and open it in Chrome. It contains the model, pronunciation dictionary and SIMD engine. No server is needed.

To rebuild from this directory, set `WASI_SDK_PATH` to a WASI SDK installation and supply the downloaded HTML as the voice source. The packager checks the embedded voice digest.

```sh
sh build.sh
python3 package.py /path/to/long-tts.html --out rebuilt.html
```

The browser uses a single worker. The model's main FP16 matrices are unpacked to FP32 at initialization. Each request returns a complete 24 kHz mono WAV file.

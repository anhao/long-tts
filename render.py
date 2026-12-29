"""Standalone Mandarin inference from a local weight package (compute in FP32)."""

from mandarin import *
from lang import *
from frontend import normalize
import soundfile as sf


def unpack(t, b):
    if torch.is_tensor(t):
        return t.float()
    q, s, shape = t
    if b == 4:
        q = torch.stack([q & 15, q >> 4], 1).flatten().to(torch.int8) - 8
    return (q.view(len(s), -1).float() * s.float()).flatten()[: np.prod(shape)].reshape(shape)


class Speaker:
    def __init__(self, path="FP16.pt", device="cpu"):
        pkg = torch.load(path, map_location="cpu", weights_only=True)
        if pkg.get("bits", 16) not in (4, 8, 16, 32):
            raise ValueError("Unsupported storage precision")
        self.vocab, self.lex = pkg["vocab"], pkg["lex"]
        self.step = pkg["step"]
        self.device = device
        self.net = MandarinVoice(self.vocab)
        self.net.load_state_dict(
            {key: unpack(t, pkg.get("bits", 16)) for key, t in pkg["model"].items()}
        )
        self.net.to(device).eval()

    @torch.inference_mode()
    def speak(
        self,
        text,
        style="plain",
        speed=1.0,
        intensity=1.0,
        ctrl=(0.0, 0.0, 0.0, 0.0),
        phase=1.50,
        detail=False,
        seed=19,
    ):
        # [bright]太棒啦！[gentle]慢一点，别着急。
        assert 0.6 <= speed <= 1.6 and 0 <= intensity <= 1.4 and 0 <= phase <= 2.1
        words = []
        moods = []
        for label, s in re.findall(r"\[([a-z]+)\]([^\[]*)", "[" + style + "]" + text):
            if label not in styles:
                raise ValueError("Unknown style " + label)
            s = normalize(s)
            if not s.strip():
                continue
            if not re.fullmatch("[一-鿿，。？！：、；…,.!?\\s]+", s):
                raise ValueError(s)
            words.append(s)
            for phrase in re.findall("[一-鿿]+", s):
                moods.extend([styles.index(label)] * (len(phrase) + 1))
        if not moods or len(moods) > 180:
            raise ValueError("请按短句输入中文")
        i, t, c, ch = tokenize("".join(words), self.vocab, self.lex)
        if len(moods) + 1 != len(i):
            raise ValueError("在逗号或句号之后放置语气标签")
        m = torch.as_tensor(
            np.column_stack((i, t, np.zeros_like(i), ch, c)),
            dtype=torch.float32,
            device=self.device,
        )[None]
        mode = F.one_hot(torch.tensor([moods[0]] + moods, device=self.device), 8).float()[None]
        mode = mode * intensity
        mode[..., 0] += 1 - intensity
        ctl = (
            torch.tensor(ctrl, device=self.device, dtype=torch.float32)
            .view(1, 1, 4)
            .expand(1, len(i), 4)
        )
        h, logd, pa = self.net.encode(m, mode, ctl)
        pause = m[..., 0].eq(1)
        du = torch.expm1(logd.clamp(0, 4.35)) / speed
        du = torch.where(pause, du.clamp(2, 48), du.clamp(6, 52))
        du = torch.where(pause & (pa < -0.6), du.clamp_max(5), du).round().long()
        du[:, 0].clamp_(4, 16)
        du[:, -1].clamp_(6, 30)
        size = int(du.sum())
        frame = torch.arange(size, device=self.device)[None]
        hidden, trace, mask = self.net.frame(h, du, frame)
        fp, vu, eg = trace.unbind(-1)
        smooth = lambda a, n: F.avg_pool1d(a[:, None], n, 1, n // 2, count_include_pad=False)[:, 0]
        fp = 0.7 * fp + 0.3 * smooth(fp, 3)
        guide = torch.stack([fp, vu.sigmoid(), eg], -1)
        ac = self.net.decode(hidden, guide, mask)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn((1, size * 256), device="cpu", generator=gen).to(self.device)
        rot = None
        if phase > 0:
            field = torch.randn(1, 257, size * 2 + 3, device="cpu", generator=gen).to(self.device)
            freq = torch.arange(257, device=self.device) * 24000.0 / 512.0
            # Smooth phase diffusion above the fundamental. At stronger settings,
            # restore part of the expected high-band energy lost in overlap-add.
            mix = (phase - 0.46) / 0.85 if phase > 0.46 else 0.0
            mix = min(1.0, mix)
            spread = ((freq - 700) / (2400 - 600 * mix)).clamp(0, 1)
            rot = F.avg_pool1d(field, 5, 1, 2).transpose(1, 2) * math.sqrt(5) * spread * phase
            if mix > 0:
                gain = (
                    ((freq - 700) / 1800).clamp(0, 1)
                    * (1.1 + 2.1 * torch.exp(-((freq - 3300) / 1950).square()))
                    * mix
                )
                rot = torch.polar(torch.exp(gain / 8.686).view(1, 1, -1), rot)
        f0 = 225.0 * torch.exp2((fp * 4.5).clamp(-13, 13) / 12)
        wave = self.net.source(ac, f0, du.sum(1), noise=noise, harmonic_phase=rot)
        # A sub-millisecond symmetric FIR corrects the small measured upper-band deficit.
        # The broad correction goes back to zero near Nyquist.
        if phase > 0.46:
            db = np.interp(
                np.linspace(0, 12000, 257),
                [0, 900, 1600, 2300, 3700, 6200, 8200, 12000],
                [0, 0, 0.45, 1.65, 1.85, 1.25, 0.15, 0],
            )
            taps = np.fft.fftshift(np.fft.irfft(10 ** (db * mix / 20)))[245:268] * np.hanning(23)
            kernel = torch.as_tensor(taps / taps.sum(), device=self.device, dtype=wave.dtype)
            wave = F.conv1d(wave[:, None], kernel[None, None], padding=11)[:, 0]
        # Smooth attenuation on *predicted pauses only*, no hard zeroing inside speech.
        ix = torch.searchsorted(du.cumsum(1), frame, right=True)
        gain = smooth(((-eg * 2 - 2.3) * 0.62).clamp(0, 1) * pause.gather(1, ix), 5)
        wave *= torch.exp(
            -1.8
            * F.interpolate(gain[:, None], size=wave.size(1), mode="linear", align_corners=False)[
                :, 0
            ]
        )
        y = wave[0].cpu().numpy()
        assert np.isfinite(y).all()
        y[:280] *= np.linspace(0, 1, 280)
        y[-650:] *= np.linspace(1, 0, 650)
        y *= min(1.0, 0.95 / max(float(np.max(abs(y))), 0.01))
        if detail:
            return y, du[0].cpu().tolist(), i.tolist()
        return y


if __name__ == "__main__":
    import argparse

    a = argparse.ArgumentParser()
    a.add_argument("text")
    a.add_argument("--model", default="FP16.pt")
    a.add_argument("--out", default="speech.wav")
    a.add_argument("--style", choices=styles, default="plain")
    a.add_argument("--intensity", type=float, default=1.0)
    a.add_argument("--speed", type=float, default=1.0)
    x = a.parse_args()
    torch.set_num_threads(3)
    sf.write(
        x.out,
        Speaker(x.model).speak(x.text, x.style, x.speed, x.intensity),
        24000,
        subtype="PCM_16",
    )

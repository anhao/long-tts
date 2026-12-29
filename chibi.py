# Adapted from simulacra-inc/chibi-tts, Apache-2.0. See Apache-2.0.txt and NOTICE.
# Changes for long-tts 1.0: graph-safe four-way overlap-add, new controls,
# Mandarin model and waveform training objective, reduced critics.
"""The network: a transformer that predicts durations, pitch, voicing and energy, and a source-filter head that shapes a
pulse train and noise with per-frame filters into a 24 kHz waveform. ``render.py`` runs it stage by stage.

Shapes: hidden [B, T, C], frame features [B, T], waveform [B, S]. Frame i is centred on sample i * hop.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F


def length_mask(lengths, size=None):
    size = int(lengths.max()) if size is None else size
    return torch.arange(size, device=lengths.device)[None, :] < lengths[:, None]


def rotary_table(size, width, device):
    inverse = 1.0 / (
        10000 ** (torch.arange(0, width, 2, device=device, dtype=torch.float32) / width)
    )
    angle = torch.arange(size, device=device, dtype=torch.float32)[:, None] * inverse[None]
    return angle.cos(), angle.sin()


def rotate(x, table):
    cos, sin = table[0].to(x.dtype), table[1].to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    """Self-attention with rotary positions, so longer utterances than in training stay in range."""

    def __init__(self, channels, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(channels, 3 * channels)
        self.out = nn.Linear(channels, channels)

    def forward(self, x, mask, table):
        b, t, c = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(
            rotate(q, table),
            rotate(k, table),
            v,
            attn_mask=mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(y.transpose(1, 2).reshape(b, t, c))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.channels)
        self.attention = Attention(c.channels, c.heads, c.dropout)
        self.norm2 = nn.LayerNorm(c.channels)
        self.depthwise = nn.Conv1d(
            c.channels, c.channels, c.kernel, padding=c.kernel // 2, groups=c.channels
        )
        self.expand = nn.Linear(c.channels, c.feedforward)
        self.project = nn.Linear(c.feedforward, c.channels)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x, mask, table):
        keep = mask[..., None]
        x = (x + self.dropout(self.attention(self.norm1(x), mask, table))) * keep
        y = self.depthwise((self.norm2(x) * keep).transpose(1, 2)).transpose(1, 2)
        y = self.project(self.dropout(F.gelu(self.expand(y))))
        return (x + self.dropout(y)) * keep


class Stack(nn.Module):
    def __init__(self, c, layers):
        super().__init__()
        self.blocks = nn.ModuleList(Block(c) for _ in range(layers))
        self.norm = nn.LayerNorm(c.channels)
        self.width = c.channels // c.heads

    def forward(self, x, mask):
        table = rotary_table(x.shape[1], self.width, x.device)
        for block in self.blocks:
            x = block(x, mask, table)
        return self.norm(x) * mask[..., None]


class Predictor(nn.Module):
    def __init__(self, c, outputs):
        super().__init__()
        p = c.predictor_channels
        self.conv1 = nn.Conv1d(c.channels, p, 3, padding=1)
        self.conv2 = nn.Conv1d(p, p, 3, padding=1)
        self.norm1, self.norm2 = nn.LayerNorm(p), nn.LayerNorm(p)
        self.drop = nn.Dropout(c.dropout)
        self.out = nn.Linear(p, outputs)

    def forward(self, x, mask):
        x = self.conv1((x * mask[..., None]).transpose(1, 2)).transpose(1, 2)
        x = self.drop(self.norm1(F.gelu(x))) * mask[..., None]
        x = self.conv2(x.transpose(1, 2)).transpose(1, 2)
        x = self.drop(self.norm2(F.gelu(x)))
        return self.out(x) * mask[..., None]


PHASE_STEPS = 1 << 24


def pulse_train(f0, sample_rate, hop, limit=0.47, phase=None):
    """Band-limited pulse train [B, T*hop] with unit power for f0 [B, T] in Hz.

    The frequency is interpolated between frames in the log domain, and all harmonics below
    ``limit * sample_rate`` are summed in closed form, the top one faded by its fraction. The phase
    is summed in float32 within each frame and carried across frames as integer fractions of a
    cycle, so it stays exact without float64 (which the Mac GPU and WebAssembly lack).
    """
    knots = torch.log(f0.float().clamp_min(1.0))
    knots = torch.cat((knots, knots[:, -1:]), dim=1)
    ramp = torch.arange(hop, device=f0.device, dtype=torch.float32) / hop
    frequency = torch.exp(knots[:, :-1, None] * (1 - ramp) + knots[:, 1:, None] * ramp)
    within = torch.cumsum(frequency / sample_rate, dim=2)
    frame_cycles = within[:, :, -1]
    steps = torch.round((frame_cycles - torch.floor(frame_cycles)) * PHASE_STEPS).long()
    start = (
        torch.remainder(torch.cumsum(steps, dim=1) - steps, PHASE_STEPS).to(within.dtype)
        / PHASE_STEPS
    )
    cycles = (within + start[:, :, None]).flatten(1)
    if phase is not None:
        cycles = cycles + phase.float()[:, None] / (2 * math.pi)
    theta = 2 * math.pi * (cycles - torch.floor(cycles))
    frequency = frequency.flatten(1)
    harmonics = (limit * sample_rate / frequency).clamp_min(1.0)
    whole = torch.floor(harmonics)
    denominator = 2 * torch.sin(theta / 2)
    tiny = denominator.abs() < 1e-6
    core = torch.where(
        tiny,
        whole,
        torch.sin((whole + 0.5) * theta)
        / torch.where(tiny, torch.ones_like(denominator), denominator)
        - 0.5,
    )
    wave = core + (harmonics - whole) * torch.cos((whole + 1) * theta)
    return wave * torch.sqrt(2.0 / harmonics)


def filtered(source, response, fft, hop, window):
    """Time-varying filtering: response [B, frames, bins] multiplies the STFT."""
    spectrum = torch.stft(
        source, fft, hop, window=window, center=True, pad_mode="constant", return_complex=True
    )
    if spectrum.shape[-1] != response.shape[1]:
        raise ValueError("filter frames do not match the source")
    frames = torch.fft.irfft((spectrum.transpose(1, 2) * response).contiguous(), n=fft) * window
    n = source.size(-1) // hop
    z = F.pad(frames.unflatten(-1, (4, hop)), (0, 0, 0, 0, 0, 1))
    wave = (
        z[:, 2 : n + 2, 0]
        + z[:, 1 : n + 1, 1]
        + z[:, :n, 2]
        + F.pad(z[:, : n - 1, 3], (0, 0, 1, 0))
    )
    weight = window.square().view(4, hop)
    # The caller drops the last two hops. Normalize only the requested samples.
    return torch.cat((wave[:, 0] / weight[:3].sum(0), wave[:, 1:].flatten(1) / 1.5), 1)


def cepstrum_response(causal, anticausal, fft):
    """Frequency response exp(FFT(cepstrum)): minimum phase from the causal coefficients, plus a
    maximum-phase part from the anticausal ones."""
    buffer = causal.new_zeros(*causal.shape[:-1], fft)
    buffer[..., : causal.shape[-1]] = causal
    if anticausal is not None:
        buffer[..., fft - anticausal.shape[-1] :] = anticausal.flip(-1)
    spectrum = torch.fft.rfft(buffer, dim=-1)
    return torch.polar(torch.exp(spectrum.real.clamp(-14, 6)), spectrum.imag)


class SourceFilter(nn.Module):
    """Harmonic and noise branches, each shaped by a filter that two linear heads set per frame."""

    def __init__(self, c):
        super().__init__()
        self.config = c
        self.harmonic_steps, self.noise_steps = c.hop // c.synth_hop, c.hop // c.noise_hop
        self.harmonic = nn.Linear(c.channels, c.cep_causal + c.cep_anti + self.harmonic_steps)
        self.noise = nn.Linear(c.channels, c.noise_cep + self.noise_steps)
        for head, level in (
            (self.harmonic, -1.5),
            (self.noise, -2.5),
        ):  # start quiet and spectrally flat
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            head.bias.data[0] = level

        def lifter(size, first):
            scale = 1.0 / (1.0 + torch.arange(first, first + size, dtype=torch.float32) / 4)
            if first == 0:
                scale[0] = 2.0  # coefficient 0 is the log gain and needs range
            return scale

        self.register_buffer("causal_lifter", lifter(c.cep_causal, 0), persistent=False)
        self.register_buffer("anti_lifter", lifter(c.cep_anti, 1), persistent=False)
        self.register_buffer("noise_lifter", lifter(c.noise_cep, 0), persistent=False)
        self.register_buffer("synth_window", torch.hann_window(c.synth_fft), persistent=False)
        self.register_buffer("noise_window", torch.hann_window(c.noise_fft), persistent=False)

    @staticmethod
    def _take(values, index):
        return values.gather(1, index[..., None].expand(-1, -1, values.shape[-1]))

    def _subframes(self, frames, lengths, steps):
        """Sub-frame j uses frame j // steps. Past an utterance's end the last sub-frame repeats, so
        padding never changes its audio; three more cover the half window appended to the source."""
        sub = torch.arange(steps * frames + 3, device=lengths.device)[None].expand(len(lengths), -1)
        return torch.minimum(sub, (steps * lengths - 1).clamp_min(0)[:, None])

    @staticmethod
    def _shape(source, response, fft, hop, window):
        # Half a window of zeros after the end keeps an utterance's last frames the same in a batch.
        return filtered(F.pad(source, (0, fft // 2)), response, fft, hop, window)[
            :, : source.shape[-1]
        ]

    def forward(self, hidden, f0, lengths, noise=None, phase=None, harmonic_phase=None):
        """``harmonic_phase`` [B, sub-frames, bins] from ``phase_field`` rotates the harmonic response."""
        c = self.config
        frames = hidden.shape[1]
        samples = frames * c.hop
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            hidden = hidden.float()
            audible = length_mask(lengths * c.hop, samples)
            last = (lengths - 1).clamp_min(0)[:, None]
            # The harmonic envelope is interpolated between frames, with one gain per sub-frame.
            h = self.harmonic(hidden)
            split = c.cep_causal + c.cep_anti
            sub = self._subframes(frames, lengths, self.harmonic_steps)
            here, following = (
                sub // self.harmonic_steps,
                torch.minimum((sub + 1) // self.harmonic_steps, last),
            )
            causal = (
                0.5
                * (
                    self._take(h[..., : c.cep_causal], here)
                    + self._take(h[..., : c.cep_causal], following)
                )
                * self.causal_lifter
            )
            anti = (
                0.5
                * (
                    self._take(h[..., c.cep_causal : split], here)
                    + self._take(h[..., c.cep_causal : split], following)
                )
                * self.anti_lifter
            )
            causal = torch.cat(
                (
                    causal[..., :1] + h[..., split:].flatten(1).gather(1, sub)[..., None],
                    causal[..., 1:],
                ),
                dim=-1,
            )
            harmonic_response = cepstrum_response(causal, anti, c.synth_fft)
            if harmonic_phase is not None:
                harmonic_response = harmonic_response * (
                    harmonic_phase
                    if harmonic_phase.is_complex()
                    else torch.polar(torch.ones_like(harmonic_phase), harmonic_phase.float())
                )
            # The noise envelope changes per frame, with four gains per frame for sharp consonants.
            n = self.noise(hidden)
            sub = self._subframes(frames, lengths, self.noise_steps)
            shape = self._take(n[..., : c.noise_cep], sub // self.noise_steps) * self.noise_lifter
            shape = torch.cat(
                (
                    shape[..., :1] + n[..., c.noise_cep :].flatten(1).gather(1, sub)[..., None],
                    shape[..., 1:],
                ),
                dim=-1,
            )
            noise_response = cepstrum_response(shape, None, c.noise_fft)
            # Hold the last pitch through padding, so the glide in the final frame ignores the batch.
            f0 = f0.float().gather(
                1, torch.minimum(torch.arange(frames, device=f0.device)[None], last)
            )
            pulses = pulse_train(f0, c.sample_rate, c.hop, c.harmonic_limit, phase) * audible
            if noise is None:
                noise = torch.randn(hidden.shape[0], samples, device=hidden.device)
            wave = self._shape(
                pulses, harmonic_response, c.synth_fft, c.synth_hop, self.synth_window
            ) + self._shape(
                noise * audible, noise_response, c.noise_fft, c.noise_hop, self.noise_window
            )
            return wave * audible

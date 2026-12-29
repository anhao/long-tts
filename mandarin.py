from chibi import *
from types import SimpleNamespace


def spec():
    return SimpleNamespace(
        channels=256,
        heads=4,
        kernel=5,
        feedforward=768,
        dropout=0.06,
        predictor_channels=160,
        sample_rate=24000,
        hop=256,
        synth_hop=128,
        noise_hop=64,
        synth_fft=512,
        noise_fft=256,
        cep_causal=96,
        cep_anti=16,
        noise_cep=40,
        harmonic_limit=0.455,
    )


def unit_table(vocab):
    initial = ["zh", "ch", "sh"] + list("bpmfdtnlgkhjqxrzcsyw")
    ini = {}
    fin = {}
    table = []
    for u in vocab:
        a = next((k for k in initial if u.startswith(k)), "")
        table.append([ini.setdefault(a, len(ini)), fin.setdefault(u[len(a) :], len(fin))])
    assert len(ini) <= 32 and len(fin) <= 128
    return torch.tensor(table)


class MandarinVoice(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        c = spec()
        d = c.channels
        self.register_buffer("parts", unit_table(vocab), persistent=False)
        self.syllable = nn.Embedding(len(vocab), d, padding_idx=0)
        self.initial = nn.Embedding(32, d)
        self.final = nn.Embedding(128, d)
        self.tone = nn.Embedding(6, d)
        self.mark = nn.Embedding(6, d)
        self.char = nn.Sequential(
            nn.Embedding(3072, 96, padding_idx=0), nn.Linear(96, d, bias=False)
        )
        self.ctx = nn.Linear(4, d)
        self.expression = nn.Linear(8, d, bias=False)
        nn.init.normal_(self.expression.weight, std=0.48)
        self.strength = nn.Sequential(nn.Linear(4, 96), nn.SiLU(), nn.Linear(96, d))
        self.text = Stack(c, 4)
        self.duration = Predictor(c, 2)
        self.position = nn.Linear(7, d)
        self.prosody = Stack(c, 2)
        self.trace = nn.Linear(d, 3)
        self.condition = nn.Linear(3, d)
        self.sound = Stack(c, 6)
        self.source = SourceFilter(c)

    def encode(self, m, style, controls):
        # Per-token mixture of speaking styles and continuous measured phrase cues.
        i, t, _, h, mk = m[..., :5].long().unbind(-1)
        mask = i.ne(0)
        a, b = self.parts[i].unbind(-1)
        emb = (
            self.syllable(i)
            + 0.65 * (self.initial(a) + self.final(b))
            + 0.64 * self.tone(t)
            + 0.44 * self.char(h)
        )
        emb = emb + self.mark(mk) * (0.16 + 0.53 * m[..., 5:6]) + self.ctx(m[..., 5:])
        expr = self.expression(style) + self.strength(controls)
        x = self.text((emb + expr) * mask[..., None], mask)
        y = self.duration(x, mask).float()
        return x + 0.42 * expr, y[..., 0] + 3, y[..., 1]

    def frame(self, x, dur, frame):
        ends = dur.cumsum(1)
        ix = torch.searchsorted(ends, frame.contiguous(), right=True).clamp_max(dur.size(1) - 1)
        n = dur.gather(1, ix).float().clamp_min(1)
        left = frame - ends.gather(1, ix) + n
        r = (left + 0.5) / n
        pos = torch.stack(
            [
                r,
                1 - r,
                n.log() / 3,
                (left * (-0.42)).exp(),
                ((left - n + 1) * 0.42).exp(),
                torch.cos(r * 3.14159),
                torch.sin(r * 3.14159),
            ],
            -1,
        )
        mask = frame < ends[:, -1:]
        h = x.gather(1, ix[..., None].expand(-1, -1, x.size(-1))) + self.position(pos.clamp(-5, 5))
        y = self.prosody(h * mask[..., None], mask)
        return y, self.trace(y).float(), mask

    def decode(self, y, guide, mask):
        return self.sound((y + self.condition(guide)) * mask[..., None], mask)

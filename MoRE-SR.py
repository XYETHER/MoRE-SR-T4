import torch
from torch import nn
import torch.nn.functional as F
FULL = dict(W=[48, 96, 160, 288, 512], enc=[1, 1, 1, 3, 4], dec=[1, 1, 1, 1], ms=1)
MW = (16, 32, 64, 128)
DEFAULT = [75.0, 70.0, 0.0, 31.0, 13.0, 27.0]
A = lambda x: F.leaky_relu(x, 0.1)

class Stage(nn.Module):

    def __init__(s, a, c, n):
        super().__init__()
        s.inp = nn.Conv2d(a, c, 3, padding=1)
        s.blocks = nn.ModuleList([nn.Conv2d(c, c, 3, padding=1) for _ in range(n)])

    def forward(s, x, film=None):
        x = s.inp(x)
        if film is not None:
            g, b = film.chunk(2, 1)
            x = x * (1 + g) + b
        x = A(x)
        for c in s.blocks:
            x = A(c(x))
        return x

class Pyr(nn.Module):

    def __init__(s, W, i, o, enc, dec):
        super().__init__()
        s.enc = nn.ModuleList()
        s.proj = nn.ModuleList()
        s.dec = nn.ModuleList()
        c = i
        for w, n in zip(W, enc):
            s.enc.append(Stage(c, w, n))
            c = w
        for w, n in zip(W[-2::-1], dec):
            s.proj.append(nn.Conv2d(c, w, 1))
            s.dec.append(Stage(w, w, n))
            c = w
        s.head = nn.Conv2d(c, o, 3, padding=1)

    def forward(s, x, f=None):
        K = []
        L = len(s.enc)
        for i, l in enumerate(s.enc):
            if i:
                x = F.avg_pool2d(x, 2)
            x = l(x, f and f[i])
            K.append(x)
        for j, (p, l) in enumerate(zip(s.proj, s.dec)):
            x = l(F.interpolate(p(x), scale_factor=2.0, mode='nearest') + K[-2 - j], f and f[L + j])
        return s.head(x)

def film(n):
    return nn.Sequential(nn.Linear(21, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, n))

def pairs(v):
    v = v.float() / 100
    i, j = torch.triu_indices(6, 6, offset=1, device=v.device)
    return torch.cat((v, v[:, i] * v[:, j]), 1)
up = lambda x: F.interpolate(x.float(), scale_factor=2.0, mode='bicubic', align_corners=False).clamp(0, 1)

class Slim(nn.Module):

    def __init__(s, cfg=FULL):
        super().__init__()
        s.cfg = cfg
        W = list(cfg['W'])
        s.dims = W + W[-2::-1]
        s.motion = Pyr(MW, 6, 3, (1, 1, 1, 4), (1, 1, 1))
        s.restore = Pyr(W, 16, 12, cfg['enc'], cfg['dec'])
        s.film = film(sum(s.dims) * 2)

    def condition(s, v):
        return list(s.film(pairs(v).to(s.film[0].weight.dtype))[:, :, None, None].split([d * 2 for d in s.dims], 1))

    def past(s, x, prev, hist):
        b, _, h, w = x.shape
        z = torch.cat((x, prev), 1).float()
        ms = s.cfg['ms']
        if ms > 1:
            z = F.avg_pool2d(z, ms)
        fl = s.motion(z.to(s.film[0].weight.dtype)).float()
        if ms > 1:
            fl = F.interpolate(fl, scale_factor=float(ms), mode='bilinear', align_corners=False) * torch.tensor([ms * 1.0, ms * 1.0, 1.0], device=x.device).view(1, 3, 1, 1)
        dx, dy, cf = fl.split(1, 1)
        ys = (torch.arange(2 * h, device=x.device, dtype=torch.float32) + 0.5) / h - 1
        xs = (torch.arange(2 * w, device=x.device, dtype=torch.float32) + 0.5) / w - 1
        uv = F.interpolate(torch.cat((dx * (2 / w), dy * (2 / h)), 1), scale_factor=2.0, mode='bilinear', align_corners=False)
        al = F.grid_sample(hist.float(), torch.stack((xs[None, None, :] + uv[:, 0], ys[None, :, None] + uv[:, 1]), -1), align_corners=False, padding_mode='border')
        return torch.cat((F.pixel_unshuffle(al, 2), cf.sigmoid()), 1)

    def finish(s, x, past, v):
        return (up(x) + F.pixel_shuffle(s.restore(torch.cat((x.float(), past), 1).to(s.film[0].weight.dtype), s.condition(v)).float(), 2)).clamp(0, 1)

    def forward(s, x, v, prev=None, hist=None):
        if prev is None:
            prev, hist = (x, up(x))
        return s.finish(x, s.past(x, prev, hist), v)

class Look(nn.Module):

    def __init__(s, c, h=8, mem=0, r=3):
        super().__init__()
        s.h = h
        s.pos = nn.Conv2d(c, c, 3, padding=1, groups=c)
        s.n1, s.n2 = (nn.LayerNorm(c), nn.LayerNorm(c))
        s.q = nn.Linear(c, 3 * c)
        s.o = nn.Linear(c, c)
        s.m = nn.Sequential(nn.Linear(c, r * c), nn.GELU(), nn.Linear(r * c, c))
        s.g = nn.ParameterList((nn.Parameter(torch.full((c,), 0.1)) for _ in range(3)))
        s.mem = None
        if mem:
            s.mem = nn.Parameter(torch.zeros(mem, c))
            s.n3 = nn.LayerNorm(c)
            s.mq = nn.Linear(c, c)
            s.mk = nn.Linear(c, 2 * c)
            s.mo = nn.Linear(c, c)

    def split(s, x):
        b, n, c = x.shape
        return x.view(b, n, s.h, c // s.h).transpose(1, 2)

    def join(s, x):
        b, h, n, d = x.shape
        return x.transpose(1, 2).reshape(b, n, h * d)

    def forward(s, x):
        b, c, h, w = x.shape
        x = x + s.pos(x)
        t = x.flatten(2).transpose(1, 2)
        q, k, v = s.q(s.n1(t)).chunk(3, -1)
        t = t + s.g[0] * s.o(s.join(F.scaled_dot_product_attention(s.split(q), s.split(k), s.split(v))))
        if s.mem is not None:
            k, v = s.mk(s.mem)[None].expand(b, -1, -1).chunk(2, -1)
            t = t + s.g[2] * s.mo(s.join(F.scaled_dot_product_attention(s.split(s.mq(s.n3(t))), s.split(k), s.split(v))))
        return (t + s.g[1] * s.m(s.n2(t))).transpose(1, 2).reshape(b, c, h, w)

class Res2(nn.Module):

    def __init__(s, c):
        super().__init__()
        s.a, s.b = (nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1))

    def forward(s, x):
        return x + s.b(A(s.a(A(x))))

class FaceSlim(nn.Module):

    def __init__(s):
        super().__init__()
        W = FULL['W']
        P = (256, 192, 128, 64)
        c = 512
        s.detail = Slim(FULL)
        s.enc = nn.ModuleList()
        a = 16
        for w, n in zip(W, FULL['enc']):
            s.enc.append(Stage(a, w, n))
            a = w
        s.film = film(2 * sum(W))
        s.down = nn.Conv2d(c, c, 3, 2, 1)
        s.low = nn.Sequential(Look(c), Res2(c), Look(c))
        s.up = nn.Conv2d(c, c, 1)
        s.mid = nn.Sequential(*[Look(c, mem=256 if i % 2 else 0) for i in range(6)])
        s.pi = nn.ModuleList()
        s.pr = nn.ModuleList()
        i = c
        for j, p in enumerate(P):
            s.pi.append(nn.Conv2d(i + (288 if j == 0 else 0), p, 3, padding=1))
            s.pr.append(nn.Sequential(Res2(p), Res2(p)))
            i = p
        s.rgb = nn.Conv2d(64, 3, 3, padding=1)
        s.trust = nn.Sequential(nn.Conv2d(70, 32, 3, padding=1), nn.LeakyReLU(0.1), nn.Conv2d(32, 1, 3, padding=1))
        s.follow = nn.Parameter(torch.zeros(1, 13, 1, 1))

    def condition(s, v):
        return s.film(pairs(v).to(s.film[0].weight.dtype))[:, :, None, None].split([2 * w for w in FULL['W']], 1)

    def draw(s, x, v, past=None):
        dt = s.rgb.weight.dtype
        f = x.float()
        fm = s.condition(v)
        w = torch.cat((F.pixel_unshuffle(up(f), 2), torch.full_like(f[:, :1], 0.5)), 1)
        if past is not None:
            w = w + s.follow * (past - w)
        z = torch.cat((f, w), 1).to(dt)
        for i, l in enumerate(s.enc):
            if i:
                z = F.avg_pool2d(z, 2)
            z = l(z, fm[i])
            k = z if i == 3 else k if i > 3 else None
        d = s.low(A(s.down(z)))
        p = s.mid(z + s.up(F.interpolate(d, scale_factor=2.0, mode='nearest')))
        for j in range(4):
            u = F.interpolate(p, scale_factor=2.0, mode='nearest')
            p = s.pr[j](A(s.pi[j](torch.cat((u, k), 1) if j == 0 else u)))
        g = (s.rgb(p).float() + 0.35).clamp(0, 1)
        m = s.trust(torch.cat((p, g.to(dt), f.to(dt)), 1)).float().sigmoid()
        return m * g + (1 - m) * f

    def forward(s, x, v, prev=None, hist=None):
        D = s.detail
        c = None
        if prev is None:
            c = s.draw(x, v)
            hist = up(c)
            prev = x
        past = D.past(x, prev, hist)
        c = s.draw(x, v, past) if c is None else c
        return D.finish(c, past, v)

def make(cfg, weights):
    with torch.device('meta'):
        n = FaceSlim() if cfg['net'] == 'face' else Slim(cfg)
    n.load_state_dict({k: v.float() for k, v in weights.items()}, assign=True)
    return n.eval().requires_grad_(False)

"""CPU contract tests, not accuracy evidence."""
from types import SimpleNamespace
import torch
from torch import nn
import ci28_demand as addon
import ci28_exchange as exchange
import ci33_increment as method


def check(images=None, encoder=None):
    torch.manual_seed(3113); torch.set_num_threads(3)
    mod = SimpleNamespace(addon=addon, exchange=exchange); p = SimpleNamespace(mod=mod)
    owner = torch.tensor(method.old.OWNER)
    signs = nn.functional.one_hot(owner, 4).T.float(); signs[:, 15:] *= -1
    f = addon.Field(exchange.Field(torch.rand(25)*.7+.1, torch.ones(16)/16, signs))
    ref = nn.ModuleDict({'field':f, 'detail':method.old.Witness()})
    nets = method.build(ref); n = 5
    groups = torch.tensor([9, 2, 6, 2, 1]); raw = torch.randn(2*n, 144, 25, 1152)
    if images:
        from PIL import Image
        from fate_oia.transforms import AspectRatioLetterboxTransform
        import ci28_regfull as driver
        import ci28_fcrd as source
        import ci28_trunk as trunk
        from ci33_trial import encode
        assert len(images) == 5 and encoder
        mod.driver, mod.source = driver, source
        p.backbone = trunk.RegSmall(encoder).eval().requires_grad_(False)
        transform = AspectRatioLetterboxTransform(360, 640, patch_size=8)
        rgb = []
        for path in images:
            with Image.open(path) as im:
                rgb.append(transform(im.convert('RGB')))
        raw = encode(p, torch.stack(rgb))
        assert raw.shape == (10, 144, 25, 1152) and torch.isfinite(raw).all()
        print('RGB input smoke only, synthetic targets', len(images), flush=True)
    y = torch.randint(2, (n, 25)).float(); y = torch.cat((y, y[:, method.dual.FLIP]))
    gradients = {}
    for k, h in nets.items():
        h.train()
        loss, d, counts = method.objective(p, h, raw, y, groups.repeat(2), k, 390, True)
        loss.backward()
        assert torch.isfinite(loss) and counts.shape == (25,)
        assert all(torch.isfinite(v.grad).all() for v in h.parameters() if v.grad is not None)
        if k != 'original':
            gradients[k] = torch.cat([v.grad.detach().flatten() for v in h['detail'].cond.parameters()])
        print(k, float(loss.detach()), d.get('utility'), d.get('projected'))
        h.eval()
        with torch.no_grad():
            s = method.extract(mod, h, raw, False)
            qs, w, valid, index = method.cross_query(h['detail'], s, groups, 827, False)
            assert valid.all() and (groups[index[:n]] != groups[:, None]).all()
            assert torch.equal(index[n:], index[:n, method.PI]+n)
            assert torch.equal(qs, s['live'].gather(0, index[..., None].expand_as(s['live'])))
            a = method.read(mod, h, s, s['live'])
            z = a[0]['z']
            j = torch.tensor([1, 1+n]); single = method.extract(mod, h, raw[j], False)
            out = method.read(mod, h, single, single['live'])[0]['z']
            torch.testing.assert_close(out, z[j], atol=1.e-5, rtol=1.e-5)
            for query in (s['static'], s['swap'], qs):
                b = method.read(mod, h, s, query)
                assert torch.equal(b[0]['z'][:, 4:], z[:, 4:])
                assert not torch.equal(b[0]['z'][:, :4], z[:, :4])
                assert (b[1]['aa'].gt(0).sum(-1) == 96).all()
            if k == 'original':
                assert torch.equal(z, method.old.predict(mod, h, raw, 'paired')[1]['z'])
            else:
                assert int(h['detail'].batches) == 1
            _, w, valid, _ = method.cross_query(h['detail'], s, groups*0, 827, True)
            assert not valid.any() and not w.any()
    extra = gradients['increment']-gradients['anchor']
    for alt in ('other_action', 'literal'):
        shift = (gradients[alt]-gradients['increment']).norm()
        assert shift > 0 and extra.norm() > 0
        print('Relative query gradient change vs', alt, float(shift/extra.norm()))
    print('PASS: donor exclusion, projection, original equality, static anchor, singleton and read budget')


if __name__ == '__main__':
    import argparse, sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser()
    parser.add_argument('--encoder', type=Path)
    parser.add_argument('images', nargs='*', type=Path)
    check(**vars(parser.parse_args()))

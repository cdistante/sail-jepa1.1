"""Verify all 45 conditional drift fits from cached training embeddings."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import argparse
import json
import os

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')

def verify_inputs():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled. Remove the Python -O flag.')
    manifest = Path('SHA256SUMS').read_text().splitlines()
    for line in manifest:
        expected, name = line.split('  ', 1)
        if sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Package checksum mismatch for ' + name)
    print(f'Checked {len(manifest)} files.', flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', choices=[1, 2, 3], type=int, default=3)
    args = parser.parse_args()
    verify_inputs()
    from scripts import sail_revision_factorial as f
    from scripts.check_ph_psd_refit import digest, load
    data = f.ROOT / 'design.json'
    design = json.loads(data.read_text())
    reference = json.loads((f.ROOT / 'fit.json').read_text())
    assert digest(data) == reference['design']
    assert design['arms'] == list(f.ARMS) and len(f.ARMS) == 5
    assert list(f.SEEDS) == [42, 43, 44]
    for name, signature in {**design['parents'], **design['source']}.items():
        assert digest(name) == signature, name
    # Keep the original three reference files in place. The unmodified fit()
    # compares its recomputation with each file whenever the file exists.
    for seed, ref in zip(f.SEEDS, reference['fits'], strict=True):
        p = f.ROOT / f'drifts_{seed}.pt'
        assert ref['parent'] == seed and digest(p) == ref['digest']
        rngs = design['seeds'][str(seed)]
        assert rngs == [seed + offset for offset in f.OFFSET]
        assert set(load(p)) == {f'{rng}_{arm}' for rng in rngs for arm in f.ARMS}
    print('CPU replay with PyTorch', f.torch.__version__, 'and NumPy', f.np.__version__, flush=True)
    if str(f.torch.__version__) != design['version']:
        print('The archived build was', design['version'], 'and exact agreement is platform dependent.', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        replay = list(pool.map(f.fit, f.SEEDS))
    assert replay == reference['fits']
    verify_inputs()
    print('PASS. All 45 drift fits and the six historical reference controls match at zero tolerance.')

if __name__ == '__main__':
    main()

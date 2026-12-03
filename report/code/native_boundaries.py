"""Protocol and bounded arithmetic checks beyond the independent small-domain oracles."""
from subprocess import run


def check_boundaries(c, wl, panel):
    valid = [(c, '1 0 1 +0', '0\n'),
             (wl, '0 +1 0 1 0', '0 1 1\n'),
             (panel, '+1 0 +1 -0 0', 'radius 0/1\nwitness 0 0\nfit 0/1\n')]
    count = 0
    for exe, good, expect in valid:
        p=run([exe], input=good, text=True, capture_output=True)
        assert p.returncode == 0 and p.stdout == expect
        words=good.split()
        # A leading zero can change a token length without changing its numerical value.
        for bad in ['', ' '.join(words[:-1]), good+' extra', good+'\x00',
                    '0'*64+good, '9'*60+' '+' '.join(words[1:]),
                    '+-0 '+' '.join(words[1:]), good.replace(' ', '+', 1)]:
            p=run([exe], input=bad, text=True, capture_output=True)
            assert p.returncode == 2 and not p.stdout, (exe,repr(bad),p)
            count+=1
    for w in [10000,-10000]:
        raw='1 100000 1\n10000\n'+(f'0 0 0 {w}\n'*100000)
        p=run([c],input=raw,text=True,capture_output=True,check=True)
        assert int(p.stdout)==100000*10000*w
    return {'valid_signed_decimal':3,'malformed_rejected':count,'extreme_accumulators':2}


if __name__=='__main__':
    raise SystemExit('Run via python3 -B crosscheck.py (temporary executable paths required).')

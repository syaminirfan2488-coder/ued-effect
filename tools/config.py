# Per-clip effect configuration (times in seconds, ids = pose track ids)
CONFIG = {
 '5': dict(land=[dict(t=74/60, id=1, amp=11, dur=0.5)]),
 '7': dict(land=[dict(t=76/60, id=1, amp=7, dur=0.35, rot=0.12, dust=False)]),
 '13': dict(land=[dict(t=478/60, id=1, amp=13, dur=0.55)]),
 '1': dict(land=[dict(t=79/60, id=1, amp=10, dur=0.45)]),
 '2': dict(land=[dict(t=43/60, id=1, amp=10, dur=0.45)]),
 '9': dict(land=[dict(t=70/60, id=2, amp=9, dur=0.4), dict(t=252/60, id=3, amp=11, dur=0.5)]),
 '10': dict(land=[dict(t=610/60, id=10, amp=9, dur=0.45)]),
 '12': dict(land=[dict(t=71/60, id=1, amp=12, dur=0.5), dict(t=66/60, id=2, amp=0, dur=0.01), dict(t=70/60, id=3, amp=0, dur=0.01), dict(t=435/60, id=2, amp=9, dur=0.45)]),
 '3': dict(run=[dict(t0=2.40, t1=3.66, id=2, rate=3.0)]),
 '4': dict(density=1.3, max_alpha=0.5, run=[dict(t0=8.27, t1=9.50, id=3, rate=2.2, alpha=0.8)]),
 '8': dict(run=[dict(t0=1.30, t1=3.50, id=7, rate=3.0)]),
 '11': dict(run=[dict(t0=2.00, t1=3.40, id=3, rate=2.5, scale=0.9)]),
}

"""bearing_bench: leakage-safe features and physics rule for multi-dataset bearing fault attribution.
No constant here was tuned to labelled data, with one exception: the JNU bearing geometry was read off JNU's own
labelled recordings (see GEOM), so JNU results are not independent evidence. The rest are design choices made before scoring."""
import numpy as np
from fractions import Fraction
from scipy.signal import butter, sosfiltfilt, hilbert, resample_poly
from scipy.stats import kurtosis, skew

FS = 12000          # common rate: every dataset is resampled to CWRU's 12 kHz
REVS = 30           # window length in shaft revolutions -> resolution = shaft rate / 30
TOL = 0.015         # +-1.5 % search range around each kinematic frequency (slip, speed error)
BANDS = [(300, 5700), (500, 2000), (1500, 3000), (2500, 4000), (3500, 5000), (4200, 5700)]
FAULTS = ("Inner", "Outer", "Ball")

def orders(n, d, D):
    """Kinematic fault frequencies in multiples of shaft speed (zero contact angle)."""
    g = d / D
    return dict(BPFO=n/2*(1-g), BPFI=n/2*(1+g), BSF2=D/d*(1-g*g), FTF=.5*(1-g))   # BSF2 = 2 x ball spin

GEOM = {                                   # rolling elements, element diameter, pitch diameter
  "CWRU": [orders(9, 7.938, 39.04)],       # SKF 6205-2RS
  "MFPT": [orders(8, 0.235, 1.245)],       # NICE, inches
  "PU":   [orders(8, 6.75, 28.55)],        # 6203
  # JNU (secondary dataset). Li et al. 2013 list 10 (N205) and 11 (NU205) rollers of 7 mm, but the recordings show
  # an outer-race line at 5.40 and an inner-race line at 7.76 shaft orders, which needs 13 rollers. These two
  # geometries were read off JNU's own labelled files. The inner-race faults sit in a different bearing model from
  # the other classes, so per-file geometry would reveal the label: BOTH are scored for EVERY file.
  "JNU":  [orders(13, 7.5, 38.5), orders(13, 6.5, 38.5)],
}

def to_common_rate(x, fs):
    x = np.asarray(x, float).ravel(); x = x - x.mean()
    if fs == FS: return x
    r = Fraction(FS, int(fs)).limit_denominator(2000)
    return resample_poly(x, r.numerator, r.denominator)

def windows(x, fr):
    n = int(round(REVS * FS / fr)); return [x[i:i+n] for i in range(0, len(x)-n+1, n)]   # no overlap

_SOS = [butter(4, b, btype="band", fs=FS, output="sos") for b in BANDS]

def envelope_spectra(w):
    out = []
    for sos in _SOS:
        e = np.abs(hilbert(sosfiltfilt(sos, w)))**2
        k = kurtosis(e); e = (e - e.mean()) * np.hanning(len(e))
        out.append((np.abs(np.fft.rfft(e)), k))
    return np.fft.rfftfreq(len(w), 1/FS), out

def peak_snr(f, S, f0, fr):
    """Peak within +-TOL of f0 over the median amplitude within +-1 shaft order (local noise floor)."""
    half = max(TOL*f0, 1.01*(f[1]-f[0]))
    pk = S[np.abs(f-f0) <= half].max()
    return pk / (np.median(S[(np.abs(f-f0) <= fr) & (f > .3*fr)]) + 1e-30)

def line_score(f, S, f0, fr):              # mean log2 SNR over harmonics 1-3
    return float(np.mean([np.log2(peak_snr(f, S, h*f0, fr)) for h in (1, 2, 3)]))

TEXT = ["kurt","crest","skew","shape","impulse","centroid","spread","flatness"]
def features(w, fr, dataset):
    """Scale-free features only: absolute amplitude is a fingerprint of the recording, not of the fault."""
    a = np.abs(w); rms = np.sqrt((w**2).mean()); P = np.abs(np.fft.rfft(w*np.hanning(len(w))))**2
    ff = np.fft.rfftfreq(len(w), 1/FS); p = P/P.sum(); c = (ff*p).sum()
    F = dict(kurt=kurtosis(w), crest=a.max()/rms, skew=skew(w), shape=rms/a.mean(), impulse=a.max()/a.mean(),
             centroid=c, spread=np.sqrt(((ff-c)**2*p).sum()),
             flatness=float(np.exp(np.log(P[1:]+1e-30).mean())/P[1:].mean()))
    f, spec = envelope_spectra(w)
    def best(fn): return max(fn(S, o) for S, _ in spec for o in GEOM[dataset])
    F["s_inner"] = best(lambda S, o: line_score(f, S, o["BPFI"]*fr, fr))
    F["s_outer"] = best(lambda S, o: line_score(f, S, o["BPFO"]*fr, fr))
    F["s_ball"]  = best(lambda S, o: line_score(f, S, o["BSF2"]*fr, fr))
    F["s_shaft"] = best(lambda S, o: np.log2(peak_snr(f, S, fr, fr)))
    F["s_cage"]  = best(lambda S, o: np.log2(peak_snr(f, S, o["FTF"]*fr, fr)))
    F["sb_inner"]= best(lambda S, o: np.mean([np.log2(peak_snr(f, S, o["BPFI"]*fr+k*fr, fr)) for k in (-1,1)]))
    F["sb_ball"] = best(lambda S, o: np.mean([np.log2(peak_snr(f, S, (o["BSF2"]+k*o["FTF"])*fr, fr)) for k in (-1,1)]))
    F["env_kurt"]= max(k for _, k in spec)
    return {k: float(v) for k, v in F.items()}

def physics_rule(df, faults=FAULTS, normal_thr=None):
    """Label = fault whose kinematic line stands out most. 'Normal' if no line passes normal_thr (set on OTHER datasets)."""
    s = df[["s_"+f.lower() for f in faults]].to_numpy(); y = np.array(faults)[s.argmax(1)]
    return y if normal_thr is None else np.where(s.max(1) < normal_thr, "Normal", y)

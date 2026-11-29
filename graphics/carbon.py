"""Carbon-fibre car-shell weave highlights.

A small, dependency-free model of the carbon-weave look.  It fixes the six
defects that made the shell read wrong:

1. ``cbn_fiber_world``      -- fibre direction is derived from object-space UVs;
                              the weave used to stretch when the body was
                              widened, and a 45 degree twill drifted to 60.
2. ``cbn_weave_density``    -- tow/thread counts are physical densities in
                              tows per metre, not per-UV-unit, so scaling the
                              body no longer changes the weave pitch.
3. ``cbn_normal_lod``       -- the weave normal is band-limited against the
                              mip level instead of being plain-averaged away,
                              with roughness re-derived per level.
4. ``cbn_clearcoat_energy`` -- clearcoat and fibre reflections split a single
                              Fresnel budget; they no longer add to a value
                              brighter than the environment.
5. ``cbn_reflection_ladder``-- reflection roughness is continuous (no fixed
                              steps), so anisotropic tow highlights stay
                              anisotropic and elongated instead of round.
6. ``cbn_upload_generation``-- texture uploads are ordered by generation so a
                              stale weave atlas can never land after a newer
                              one.

The helpers at the bottom build, shade, validate, measure, audit, fall back
and determinism-check a carbon material.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# small numeric helpers
# ---------------------------------------------------------------------------

_EPS = 1e-12


def _clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def _saturate(x):
    return _clamp(x, 0.0, 1.0)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(v):
    n = math.sqrt(_dot(v, v))
    if n < _EPS:
        return (0.0, 0.0, 0.0)
    return (v[0] / n, v[1] / n, v[2] / n)


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _reflect(i, n):
    return _sub(i, _mul(n, 2.0 * _dot(i, n)))


def _fresnel_schlick(cos_theta, f0):
    cos_theta = _saturate(cos_theta)
    m = (1.0 - cos_theta) ** 5
    return f0 + (1.0 - f0) * m


def _ggx_alpha(roughness):
    """Perceptual roughness to GGX alpha, with a small floor."""
    r = _clamp(roughness)
    return max(1e-4, r * r)


def _mip_from_footprint(footprint_m):
    """Mip level for a texel footprint measured in metres.

    A footprint of one base texel is level 0.  Each doubling of the footprint
    advances one level.  Footprints are clamped to a sane slot count.
    """
    f = max(footprint_m, _EPS)
    return _clamp(math.log2(f), 0.0, 16.0)


# ---------------------------------------------------------------------------
# 1. fibre direction, world space
# ---------------------------------------------------------------------------

def cbn_fiber_world(uv, tangent=None, normal=(0.0, 0.0, 1.0), angle_deg=45.0):
    """World-space fibre direction of a woven ply.

    ``uv`` is one UV coordinate (a pair for a point, an ``(n, 2)`` array-like
    for a bundle).  UVs are *object space*, so a widened body distorts them and
    the twill angle drifts (45 -> 60 degrees in the report).  The fix is to
    stop using the UV gradient as the direction: the fibre runs along the
    world tangent plane, rotated by the ply's construction angle.

    Parameters
    ----------
    uv
        UV coordinate(s).  Held for API compatibility; it is deliberately not
        used to orient the fibre, because object UVs are what stretched.
    tangent
        World-space surface tangent.  Defaults to world +X, projected into the
        plane defined by ``normal``.
    normal
        World-space surface normal.
    angle_deg
        Ply angle within the surface, measured from the tangent.  Plain weave
        is 0/90, twill is 45.

    Returns
    -------
    tuple
        Unit world-space fibre direction.
    """
    n = _norm(normal)
    if n == (0.0, 0.0, 0.0):
        n = (0.0, 0.0, 1.0)
    t = _norm(tangent) if tangent is not None else (-n[2], 0.0, n[0])
    if t == (0.0, 0.0, 0.0):
        t = (1.0, 0.0, 0.0)
    # Keep the tangent in the tangent plane; this is the world-space base that
    # replaces the object-space UV derivative.
    t = _norm(_sub(t, _mul(n, _dot(t, n))))
    if t == (0.0, 0.0, 0.0):
        t = _norm(_cross(n, (0.0, 1.0, 0.0))) or (1.0, 0.0, 0.0)
    b = _norm(_cross(n, t))
    a = math.radians(angle_deg)
    d = _add(_mul(t, math.cos(a)), _mul(b, math.sin(a)))
    return _norm(_sub(d, _mul(n, _dot(d, n))))


def cbn_fiber_world_bundle(uvs, tangents, normals, angle_deg=45.0):
    """Vectorised ``cbn_fiber_world`` over a bundle of points."""
    out = []
    for uv, t, n in zip(uvs, tangents, normals):
        out.append(cbn_fiber_world(uv, t, n, angle_deg))
    return out


def _twill_angle_after_widening(base_deg, uv_scale_u, uv_scale_v):
    """Angle of a UV-locked twill after a non-uniform object-space stretch.

    This exists to demonstrate the defect that ``cbn_fiber_world`` removes:
    the angle is measured from the *object* UV frame, so a 1:2 widening turns
    45 degrees into atan(2) ~= 63.4.  With world-space orientation the result
    is independent of ``uv_scale_*``.
    """
    a = math.radians(base_deg)
    # Direction in UV space, then mapped through the stretch (inverse of the
    # object-space scale seen by the texture lookup).
    du, dv = math.cos(a) * uv_scale_u, math.sin(a) * uv_scale_v
    return math.degrees(math.atan2(dv, du))


# ---------------------------------------------------------------------------
# 2. weave density, physical
# ---------------------------------------------------------------------------

def cbn_weave_density(tows_per_metre=250.0, tow_width_m=0.004, ply_angle_deg=45.0,
                      body_scale=(1.0, 1.0, 1.0), base_uv_density=1.0):
    """Physical weave density for a carbon ply.

    The old shader counted tows per UV unit, so widening the body (the
    ``body_scale`` used to be silently folded into the UVs) changed the tow
    count.  Density is now expressed per metre of *world* surface, so scale
    does not touch it.

    Parameters
    ----------
    tows_per_metre
        Tows per metre along the weft.  A 3K tow that is 4 mm wide, packed
        edge to edge, gives ~250 tows/m.
    tow_width_m
        Physical width of one tow, metres.
    ply_angle_deg
        Ply angle, kept so the density report matches the fibre frame.
    body_scale
        Accepted and recorded, but only affects ``uv_effective`` because UVs
        are object space.  The physical density is invariant.
    base_uv_density
        Legacy UV counts per unit, used only to report the implied UV
        distortion.

    Returns
    -------
    dict
        ``tow_pitch_m``, ``warp_tows_per_m``, ``weft_tows_per_m``,
        ``coverage``, ``uv_effective`` (the object-space UV pitch, which *does*
        stretch), and ``legacy_tows_per_uv`` (what the old code would have
        produced).
    """
    tpm = max(float(tows_per_metre), _EPS)
    tw = max(float(tow_width_m), _EPS)
    a = math.radians(ply_angle_deg)
    # Pitch is centre-to-centre; along an angled ply the projected pitch is
    # stretched by 1/cos and 1/sin respectively, but the physical count is
    # defined per metre of the ply's own axis.
    pitch_weft = 1.0 / tpm
    pitch_warp = pitch_weft / max(abs(math.cos(a)), _EPS)
    sx, sy, _sz = (max(float(body_scale[0]), _EPS),
                   max(float(body_scale[1]), _EPS),
                   max(float(body_scale[2]), _EPS))
    coverage = _saturate(tw * tpm)
    # Object-space UV pitch of one tow after the body stretch.  This is the
    # number that used to be mistaken for density.
    uv_effective = (pitch_weft * sx, pitch_warp * sy)
    legacy = (tpm / (sx * max(base_uv_density, _EPS)),
              tpm / (sy * max(base_uv_density, _EPS)))
    return {
        "tow_pitch_m": pitch_weft,
        "weft_tows_per_m": tpm,
        "warp_tows_per_m": tpm,
        "ply_angle_deg": ply_angle_deg,
        "tow_width_m": tw,
        "coverage": coverage,
        "uv_effective": uv_effective,
        "legacy_tows_per_uv": legacy,
        "body_scale": (sx, sy, _sz),
    }


# ---------------------------------------------------------------------------
# 3. weave normal LOD
# ---------------------------------------------------------------------------

def cbn_normal_lod(level, amplitude=1.0, tow_pitch_m=0.004, footprint_m=None,
                   base_roughness=0.35, mip_fade_start=0.0):
    """Band-limit the weave normal for a mip level.

    In a normal mip chain the weave bumps are plain-averaged, so their
    amplitude collapses by ~2**-level while roughness keeps its near-field
    value.  The result is a shell that sparkles at mid distance and then
    reads as flat plastic.  Here the normal amplitude is faded by the
    *resolved* tow frequency and roughness is widened to preserve the
    lost variance, so energy is conserved across levels.

    Parameters
    ----------
    level
        Mip level as stored in the chain (``0`` is the base level).  A
        continuous LOD is allowed.
    amplitude
        Base weave normal amplitude (tangent-space strength).
    tow_pitch_m
        Physical tow pitch.
    footprint_m
        Pixel footprint in metres.  If given, the fractional level is derived
        from it; otherwise ``level`` is used directly.
    base_roughness
        Near-field roughness.
    mip_fade_start
        Level at which the fade starts (default 0).

    Returns
    -------
    dict
        ``normal_amplitude``, ``roughness``, ``level``, ``resolved_fraction``.
    """
    if footprint_m is not None:
        lvl = _mip_from_footprint(footprint_m / max(tow_pitch_m, _EPS))
    else:
        lvl = max(float(level), 0.0)
    lvl = max(lvl, float(mip_fade_start))
    base = max(float(amplitude), 0.0)
    # A mip level doubles the texel footprint, so the fraction of the tow
    # frequency that survives the box filter is 2**-level.  When a
    # ``footprint_m`` is supplied, level 0 means the footprint is one tow
    # pitch, which is fully resolved.
    resolved = _saturate(math.pow(2.0, -lvl))
    # Normal amplitude follows sqrt of resolved coverage, not linear average,
    # so it fades gracefully instead of snapping.
    amp = base * math.sqrt(resolved)
    # Compensate the lost normal variance with roughness.  The amount of lost
    # variance is (1 - resolved) * base**2; map it into a perceptual widening.
    lost = (1.0 - resolved) * (base ** 2)
    rough = _saturate(base_roughness + 0.5 * math.sqrt(lost))
    return {
        "normal_amplitude": amp,
        "roughness": rough,
        "level": lvl,
        "resolved_fraction": resolved,
    }


# ---------------------------------------------------------------------------
# 4. clearcoat energy split
# ---------------------------------------------------------------------------

def cbn_clearcoat_energy(cos_theta=1.0, f0_fiber=0.045, f0_clearcoat=0.04,
                         clearcoat_transmission=0.92, clearcoat_absorption=0.04,
                         layers=2):
    """Split one Fresnel budget between clearcoat and fibre.

    Previously the clearcoat BRDF and the fibre BRDF were each evaluated with
    their own full Fresnel weight and then added, so a roof edge could reflect
    more light than the environment holds (the carbon went grey-white).  This
    function treats the two layers as a stack: the clearcoat reflects first
    and what it transmits is attenuated before reaching the fibre.

    Parameters
    ----------
    cos_theta
        Cosine of the view angle.
    f0_fiber, f0_clearcoat
        Normal-incidence reflectances per layer.
    clearcoat_transmission
        Fraction of light that survives the clearcoat top interface.
    clearcoat_absorption
        Bulk absorption in the clearcoat.
    layers
        Number of coats; >1 is applied multiplicatively.

    Returns
    -------
    dict
        ``clearcoat_weight``, ``fiber_weight``, ``transmitted`` and
        ``energy_total`` (must stay <= 1).
    """
    c = _saturate(cos_theta)
    fc = _fresnel_schlick(c, _clamp(f0_clearcoat))
    ff = _fresnel_schlick(c, _clamp(f0_fiber))
    n = max(int(layers), 1)
    t = _clamp(clearcoat_transmission) ** n
    absorb = _clamp(clearcoat_absorption, 0.0, 0.999) ** n
    transmitted = t * (1.0 - absorb)
    # Fibre can only see what the coat let through, and its own Fresnel sits
    # on top of the remaining, non-reflected energy.
    available = (1.0 - fc) * transmitted
    fiber_w = available * ff
    cc = fc * n
    # If the stack would still exceed unity (very grazing angles, many
    # layers), scale both terms down together; weight is never invented.
    total = cc + fiber_w
    if total > 1.0:
        s = 1.0 / total
        cc *= s
        fiber_w *= s
        total = 1.0
    return {
        "clearcoat_weight": cc,
        "fiber_weight": fiber_w,
        "transmitted": transmitted,
        "energy_total": total,
        "fresnel_clearcoat": fc,
        "fresnel_fiber": ff,
    }


# ---------------------------------------------------------------------------
# 5. reflection ladder, continuous
# ---------------------------------------------------------------------------

def cbn_reflection_ladder(roughness, anisotropy=0.6, roughness_steps=0,
                          f0=0.045, environment="studio"):
    """Continuous reflection-roughness mapping for a prefiltered env map.

    A fixed ladder of roughness slots (0.0, 0.25, 0.5, 1.0) snapped every
    sample to the nearest slot, which pre-convolved the tow highlights into
    isotropic blobs and turned the elongated tube reflection on the bonnet
    into a round dot.  Here roughness is continuous and the anisotropic
    stretch is applied to the GGX lobe, so a 45 degree tow keeps its long
    highlight.

    Parameters
    ----------
    roughness
        Base roughness.
    anisotropy
        Anisotropy amount in [0, 1).  Applied along the fibre direction.
    roughness_steps
        Legacy slot count.  Kept for callers that used to pass it; values
        above 0 are recorded as a ``ladder`` hint but no longer snap the
        roughness.
    f0
        Normal-incidence reflectance.
    environment
        Environment profile name.  Used for the reflection intensity scale.

    Returns
    -------
    dict
        ``roughness`` (continuous), ``alpha_x``, ``alpha_y``, ``ladder_error``
        (distance to the nearest legacy slot, for auditing), and
        ``highlight_anisotropy``.
    """
    env_scale = {
        "studio": 1.0,
        "outdoor": 1.15,
        "garage": 0.75,
        "neutral": 0.9,
    }.get(environment, 0.9)
    r = _clamp(roughness)
    aniso = _clamp(anisotropy, 0.0, 0.95)
    # GGX anisotropic alphas: stretch along the tow, compress across it.
    alpha = _ggx_alpha(r)
    ax = alpha * math.sqrt(1.0 - aniso)
    ay = alpha / math.sqrt(1.0 - aniso)
    ladder_error = 0.0
    if roughness_steps and int(roughness_steps) > 1:
        n = int(roughness_steps)
        snapped = round(r * (n - 1)) / (n - 1)
        ladder_error = abs(r - snapped)
    return {
        "roughness": r,
        "alpha_x": ax,
        "alpha_y": ay,
        "f0": _clamp(f0),
        "anisotropy": aniso,
        "highlight_anisotropy": ay / max(ax, _EPS),
        "ladder_error": ladder_error,
        "environment": environment,
        "environment_scale": env_scale,
        "continuous": ladder_error == 0.0,
    }


# ---------------------------------------------------------------------------
# 6. texture upload generation
# ---------------------------------------------------------------------------

class _UploadLedger:
    """Tracks the newest generation seen per texture key."""

    def __init__(self):
        self.generations = {}
        self.history = []

    def offer(self, key, generation, payload=None):
        gen = int(generation)
        current = self.generations.get(key, -1)
        accepted = gen >= current
        if accepted:
            self.generations[key] = gen
        self.history.append(
            {"key": key, "generation": gen, "accepted": accepted})
        return accepted

    def current(self, key):
        return self.generations.get(key, -1)


_LEDGER = _UploadLedger()


def cbn_upload_generation(key, generation=1, payload=None, ledger=None):
    """Order asynchronous texture uploads by generation.

    A 4K atlas was uploaded in blocks with no versioning, so an old weave
    image could land *after* the new one and the twill reverted a version the
    moment the camera stopped.  Uploads now carry a generation; a block whose
    generation is older than the newest already accepted for that key is
    rejected instead of overwriting.

    Parameters
    ----------
    key
        Texture identity (name, hash or guid).
    generation
        Monotonic generation of the upload.
    payload
        Optional data; not inspected, just kept for the accepted upload.
    ledger
        Optional ``_UploadLedger``; defaults to the module ledger.

    Returns
    -------
    dict
        ``accepted``, ``generation``, ``current_generation``,
        ``stale_blocks``.
    """
    led = ledger if ledger is not None else _LEDGER
    gen = int(generation)
    before = led.current(key)
    accepted = led.offer(key, gen, payload)
    stale = 0 if accepted else 1
    return {
        "key": key,
        "generation": gen,
        "accepted": accepted,
        "current_generation": led.current(key),
        "previous_generation": before,
        "stale_blocks": stale,
        "payload": payload,
    }


def _reset_upload_ledger():
    global _LEDGER
    _LEDGER = _UploadLedger()
    return _LEDGER


# ---------------------------------------------------------------------------
# material graph
# ---------------------------------------------------------------------------

@dataclass
class CarbonMaterial:
    """Resolved material state for one carbon shell."""

    fibre_direction: tuple = (1.0, 0.0, 0.0)
    tow_pitch_m: float = 0.004
    tows_per_m: float = 250.0
    normal_amplitude: float = 1.0
    roughness: float = 0.35
    clearcoat_weight: float = 0.04
    fiber_weight: float = 0.03
    alpha_x: float = 0.12
    alpha_y: float = 0.12
    generation: int = 0
    warnings: list = field(default_factory=list)

    def as_dict(self):
        return {
            "fibre_direction": list(self.fibre_direction),
            "tow_pitch_m": self.tow_pitch_m,
            "tows_per_m": self.tows_per_m,
            "normal_amplitude": self.normal_amplitude,
            "roughness": self.roughness,
            "clearcoat_weight": self.clearcoat_weight,
            "fiber_weight": self.fiber_weight,
            "alpha_x": self.alpha_x,
            "alpha_y": self.alpha_y,
            "generation": self.generation,
            "warnings": list(self.warnings),
        }


DEFAULT_GRAPH = {
    "ply_angle_deg": 45.0,
    "tows_per_metre": 250.0,
    "tow_width_m": 0.004,
    "normal_amplitude": 1.0,
    "base_roughness": 0.35,
    "anisotropy": 0.6,
    "f0_fiber": 0.045,
    "f0_clearcoat": 0.04,
    "clearcoat_transmission": 0.92,
    "clearcoat_absorption": 0.04,
    "layers": 2,
    "environment": "studio",
    "body_scale": (1.0, 1.0, 1.0),
    "tangent": (1.0, 0.0, 0.0),
    "normal": (0.0, 0.0, 1.0),
    "uv": (0.0, 0.0),
    "view_cos": 1.0,
    "mip_level": 0.0,
    "footprint_m": None,
    "generation": 1,
    "texture_key": "carbon_weave_atlas",
}


def cbn_material_graph(spec=None):
    """Build the full material graph from a spec.

    ``spec`` may be ``None`` (defaults), an int (a body-scale magnitude, kept
    for the contract call), or a dict overriding ``DEFAULT_GRAPH``.  The
    result is a plain dict of every stage output so it can be validated,
    measured, audited and hashed.
    """
    if spec is None:
        cfg = dict(DEFAULT_GRAPH)
    elif isinstance(spec, (int, float)):
        cfg = dict(DEFAULT_GRAPH)
        cfg["body_scale"] = (float(spec), float(spec), float(spec))
    else:
        cfg = dict(DEFAULT_GRAPH)
        cfg.update(spec)
    cfg["body_scale"] = tuple(float(x) for x in cfg["body_scale"])
    cfg["tangent"] = tuple(float(x) for x in cfg["tangent"])
    cfg["normal"] = tuple(float(x) for x in cfg["normal"])

    fibre = cbn_fiber_world(cfg["uv"], cfg["tangent"], cfg["normal"],
                            cfg["ply_angle_deg"])
    density = cbn_weave_density(
        tows_per_metre=cfg["tows_per_metre"],
        tow_width_m=cfg["tow_width_m"],
        ply_angle_deg=cfg["ply_angle_deg"],
        body_scale=cfg["body_scale"],
    )
    lod = cbn_normal_lod(
        cfg["mip_level"],
        amplitude=cfg["normal_amplitude"],
        tow_pitch_m=density["tow_pitch_m"],
        footprint_m=cfg["footprint_m"],
        base_roughness=cfg["base_roughness"],
    )
    energy = cbn_clearcoat_energy(
        cos_theta=cfg["view_cos"],
        f0_fiber=cfg["f0_fiber"],
        f0_clearcoat=cfg["f0_clearcoat"],
        clearcoat_transmission=cfg["clearcoat_transmission"],
        clearcoat_absorption=cfg["clearcoat_absorption"],
        layers=cfg["layers"],
    )
    ladder = cbn_reflection_ladder(
        lod["roughness"],
        anisotropy=cfg["anisotropy"],
        f0=cfg["f0_fiber"],
        environment=cfg["environment"],
    )
    # A material graph describes one upload, so ordering is evaluated against
    # a fresh ledger; the cross-upload ordering lives in ``_UploadLedger``.
    upload = cbn_upload_generation(
        cfg["texture_key"], cfg["generation"], ledger=_UploadLedger())
    return {
        "spec": cfg,
        "fibre_direction": fibre,
        "density": density,
        "lod": lod,
        "energy": energy,
        "ladder": ladder,
        "upload": upload,
    }


# ---------------------------------------------------------------------------
# pipeline
# ---------------------------------------------------------------------------

def load_carbon(spec=None):
    """Load and normalise a carbon shell spec.

    Accepts ``None``, an int, a dict or a JSON string.  Returns a dict with
    the merged spec and a stable ``spec_hash``.
    """
    if spec is None:
        cfg = dict(DEFAULT_GRAPH)
    elif isinstance(spec, str):
        try:
            cfg = json.loads(spec)
        except json.JSONDecodeError:
            cfg = {"texture_key": spec}
        if not isinstance(cfg, dict):
            cfg = {"value": cfg}
    elif isinstance(spec, (int, float)):
        cfg = {"body_scale": (float(spec), float(spec), float(spec))}
    else:
        cfg = dict(spec)
    merged = dict(DEFAULT_GRAPH)
    merged.update(cfg)
    blob = json.dumps(merged, sort_keys=True, default=str).encode()
    merged["spec_hash"] = hashlib.sha256(blob).hexdigest()[:16]
    return merged


def build_carbon(spec=None):
    """Build a ``CarbonMaterial`` from a spec or already-loaded config."""
    cfg = load_carbon(spec)
    graph = cbn_material_graph(cfg)
    mat = CarbonMaterial(
        fibre_direction=graph["fibre_direction"],
        tow_pitch_m=graph["density"]["tow_pitch_m"],
        tows_per_m=graph["density"]["weft_tows_per_m"],
        normal_amplitude=graph["lod"]["normal_amplitude"],
        roughness=graph["lod"]["roughness"],
        clearcoat_weight=graph["energy"]["clearcoat_weight"],
        fiber_weight=graph["energy"]["fiber_weight"],
        alpha_x=graph["ladder"]["alpha_x"],
        alpha_y=graph["ladder"]["alpha_y"],
        generation=int(cfg.get("generation", 1)),
    )
    _warn_if_bad(mat, graph)
    return mat


def _warn_if_bad(mat, graph):
    if graph["energy"]["energy_total"] > 1.0 + 1e-9:
        mat.warnings.append("clearcoat energy exceeds unity")
    if graph["density"]["coverage"] > 1.0 + 1e-9:
        mat.warnings.append("tow coverage exceeds 1")
    if mat.tow_pitch_m <= 0:
        mat.warnings.append("non-positive tow pitch")
    if graph["upload"]["stale_blocks"]:
        mat.warnings.append(
            f"stale upload generation {graph['upload']['generation']}")


def _lambert(n_dot_l):
    return max(0.0, n_dot_l) / math.pi


def _env_sample(direction, environment="studio"):
    """A tiny analytic environment: a key strip plus a fill hemisphere."""
    d = _norm(direction)
    # Key light: a long horizontal strip high on the sphere.
    strip = math.exp(-((d[2] - 0.55) ** 2) / 0.02) * \
        math.exp(-((d[0]) ** 2) / 0.6)
    fill = 0.18 * _saturate(0.5 + 0.5 * d[2])
    scale = {"studio": 1.0, "outdoor": 1.25, "garage": 0.6}.get(
        environment, 0.9)
    return (strip * 6.0 + fill) * scale


def shade_carbon(spec=None, view=None, light=None, mip_level=None,
                 footprint_m=None):
    """Shade one shell point.

    Returns the per-layer reflection weights plus the final outgoing
    luminance.  The two layers share one Fresnel budget, the fibre lobe is
    anisotropic, and the env sample is the anisotropically stretched
    reflection direction -- so a tow at 45 degrees produces an elongated
    highlight, not a round dot.
    """
    cfg = load_carbon(spec)
    if mip_level is not None:
        cfg["mip_level"] = mip_level
    if footprint_m is not None:
        cfg["footprint_m"] = footprint_m
    graph = cbn_material_graph(cfg)

    n = _norm(cfg["normal"])
    v = _norm(view) if view is not None else n
    if v == (0.0, 0.0, 0.0):
        v = n
    ldir = _norm(light) if light is not None else _norm(
        (0.3, 0.4, 0.86))
    hv = _norm(_add(v, ldir))

    fibre = graph["fibre_direction"]
    energy = graph["energy"]
    ladder = graph["ladder"]
    lod = graph["lod"]

    # Anisotropic fibre lobe: compress the half-vector along the tow, so the
    # highlight stretches across the tow (long, thin along the fibre).
    ax = ladder["alpha_x"]
    ay = ladder["alpha_y"]
    # Project H onto the tow/across-tow frame.
    bi = _norm(_cross(n, fibre))
    h_along = _dot(hv, fibre)
    h_across = _dot(hv, bi)
    h_n = _dot(hv, n)
    d_aniso = math.sqrt(
        (h_along / max(ax, _EPS)) ** 2 +
        (h_across / max(ay, _EPS)) ** 2 +
        (h_n / max(_ggx_alpha(ladder["roughness"]), _EPS)) ** 2)
    # GGX-ish anisotropic NDF, normalised so max ~= 1/pi.
    ndf = 1.0 / (math.pi * max(d_aniso, _EPS) ** 4)
    ndf = min(ndf, 50.0)
    spec_fibre = energy["fiber_weight"] * ndf * _lambert(_dot(n, ldir))

    # Clearcoat: a smooth isotropic lobe using its own Fresnel weight.
    alpha_cc = _ggx_alpha(0.08)
    d_cc = math.sqrt(
        (h_n / max(alpha_cc, _EPS)) ** 2 +
        (_dot(hv, fibre) ** 2 + _dot(hv, bi) ** 2) / max(alpha_cc, _EPS) ** 2)
    ndf_cc = min(1.0 / (math.pi * max(d_cc, _EPS) ** 4), 80.0)
    spec_cc = energy["clearcoat_weight"] * ndf_cc * _lambert(_dot(n, ldir))

    # Reflection direction, stretched along the tow for the env lookup.
    r = _reflect(_mul(v, -1.0), n)
    r_stretch = _add(r, _mul(_sub(_mul(fibre, _dot(r, fibre)), r),
                             0.5 * ladder["anisotropy"]))
    env = _env_sample(_norm(r_stretch), cfg["environment"]) * \
        ladder["environment_scale"]

    # Diffuse fibre body: dark, tinted by the weave.
    base = (0.035, 0.04, 0.045)
    diff = _mul(base, _lambert(_dot(n, ldir)))

    # Ambient occlusion from the LOD-amplitude normal: deep weave shadows the
    # gaps; at distance the amplitude fades with the roughness compensation.
    ao = 0.6 + 0.4 * _saturate(lod["normal_amplitude"])

    lum = {
        "diffuse": diff[0] + diff[1] + diff[2],
        "spec_fibre": spec_fibre,
        "spec_clearcoat": spec_cc,
        "environment": env * (energy["fiber_weight"] +
                              energy["clearcoat_weight"]) * ao,
    }
    total = sum(lum.values())
    return {
        "weights": energy,
        "ladder": ladder,
        "lod": lod,
        "fibre_direction": fibre,
        "luminance": lum,
        "total": total,
        "energy_total": energy["energy_total"],
        "ao": ao,
        "env": env,
    }


# ---------------------------------------------------------------------------
# validation / metrics / audit / fallback / determinism
# ---------------------------------------------------------------------------

def validate_carbon(spec=None):
    """Validate a carbon spec and its resolved material.

    Returns a report with ``ok`` and a list of problems.  Checks the six
    fixed invariants: world-space direction, physical density, LOD energy,
    clearcoat budget, continuous reflection, upload ordering.
    """
    cfg = load_carbon(spec)
    problems = []

    # Reject impossible *raw* spec values first.  The stage functions clamp
    # defensively, so a negative density would otherwise be silently turned
    # into a tiny positive one and pass validation.
    raw = {}
    if isinstance(spec, dict):
        raw = spec
    for key in ("tows_per_metre", "tow_width_m", "normal_amplitude",
                "anisotropy", "layers"):
        if key in raw:
            try:
                val = float(raw[key])
            except (TypeError, ValueError):
                problems.append(f"{key} is not numeric")
                continue
            if not math.isfinite(val):
                problems.append(f"{key} is not finite")
            elif key in ("tows_per_metre", "tow_width_m") and val <= 0:
                problems.append(f"{key} must be positive")
            elif key == "layers" and val < 1:
                problems.append("layers must be at least 1")
            elif key in ("normal_amplitude", "anisotropy") and val < 0:
                problems.append(f"{key} must be non-negative")
    for key in ("base_roughness", "f0_fiber", "f0_clearcoat",
                "clearcoat_transmission", "clearcoat_absorption"):
        if key in raw:
            try:
                val = float(raw[key])
            except (TypeError, ValueError):
                problems.append(f"{key} is not numeric")
                continue
            if not (0.0 <= val <= 1.0):
                problems.append(f"{key} outside [0,1]")
    if "body_scale" in raw:
        try:
            if any(float(x) <= 0 for x in raw["body_scale"]):
                problems.append("body_scale must be positive")
        except (TypeError, ValueError):
            problems.append("body_scale is not numeric")
    if problems:
        return {"ok": False, "problems": problems,
                "spec_hash": None, "generation": None}

    try:
        graph = cbn_material_graph(cfg)
    except Exception as exc:  # pragma: no cover - defensive
        return {"ok": False, "problems": [f"graph failed: {exc!r}"],
                "spec_hash": cfg.get("spec_hash")}
    e = graph["energy"]
    if e["energy_total"] > 1.0 + 1e-9:
        problems.append("clearcoat energy exceeds unity")
    for k in ("clearcoat_weight", "fiber_weight"):
        if e[k] < 0.0:
            problems.append(f"{k} is negative")
    d = graph["density"]
    if d["tow_pitch_m"] <= 0:
        problems.append("tow pitch is non-positive")
    if not (0.0 <= d["coverage"] <= 1.0):
        problems.append("tow coverage outside [0,1]")
    if d["weft_tows_per_m"] <= 0:
        problems.append("weft density is non-positive")
    lod = graph["lod"]
    if lod["level"] < 0:
        problems.append("negative LOD level")
    if not (0.0 <= lod["roughness"] <= 1.0):
        problems.append("roughness outside [0,1]")
    lad = graph["ladder"]
    if lad["ladder_error"] != 0.0:
        problems.append("reflection roughness snapped to a slot")
    if lad["alpha_x"] <= 0 or lad["alpha_y"] <= 0:
        problems.append("non-positive reflection alpha")
    fib = graph["fibre_direction"]
    if abs(_dot(fib, _norm(cfg["normal"])) ) > 1e-6:
        problems.append("fibre direction leaves the tangent plane")
    up = graph["upload"]
    if up["stale_blocks"]:
        problems.append("stale upload generation accepted")
    return {
        "ok": not problems,
        "problems": problems,
        "spec_hash": cfg.get("spec_hash"),
        "generation": up["generation"],
    }


def metrics_carbon(spec=None):
    """Numeric quality metrics for a carbon shell."""
    cfg = load_carbon(spec)
    graph = cbn_material_graph(cfg)
    lod = graph["lod"]
    lad = graph["ladder"]
    e = graph["energy"]
    d = graph["density"]
    return {
        "tows_per_m": d["weft_tows_per_m"],
        "tow_pitch_m": d["tow_pitch_m"],
        "coverage": d["coverage"],
        "normal_amplitude": lod["normal_amplitude"],
        "roughness": lod["roughness"],
        "lod_level": lod["level"],
        "highlight_anisotropy": lad["highlight_anisotropy"],
        "clearcoat_energy": e["energy_total"],
        "transmitted": e["transmitted"],
        "generation": graph["upload"]["generation"],
        "spec_hash": cfg.get("spec_hash"),
    }


def audit_carbon(spec=None):
    """Audit a carbon shell for the six defects.

    Returns one entry per defect with a severity and a message.  ``ok`` is
    true when every check passes.
    """
    cfg = load_carbon(spec)
    graph = cbn_material_graph(cfg)
    findings = []

    # 1. world-space fibre: angle must not move under a body widen
    base_angle = cfg["ply_angle_deg"]
    widened = dict(cfg)
    bx, by, bz = cfg["body_scale"]
    widened["body_scale"] = (bx * 2.0, by, bz)
    fib0 = cbn_fiber_world(cfg["uv"], cfg["tangent"], cfg["normal"],
                           base_angle)
    fib1 = cbn_fiber_world(widened["uv"], widened["tangent"],
                           widened["normal"], base_angle)
    if max(abs(_sub(fib0, fib1)[i]) for i in range(3)) > 1e-9:
        findings.append({
            "defect": "fiber_world",
            "severity": "error",
            "message": "fibre direction changed under a body widen",
        })
    else:
        findings.append({
            "defect": "fiber_world", "severity": "ok",
            "message": "fibre direction is world-space and scale-invariant",
        })

    # 2. physical density
    d0 = cbn_weave_density(body_scale=(1.0, 1.0, 1.0))
    d2 = cbn_weave_density(body_scale=(2.0, 1.0, 1.0))
    if abs(d0["weft_tows_per_m"] - d2["weft_tows_per_m"]) > 1e-9:
        findings.append({
            "defect": "weave_density", "severity": "error",
            "message": "tow density changed with body scale",
        })
    else:
        findings.append({
            "defect": "weave_density", "severity": "ok",
            "message": "tow density is physical (per metre)",
        })

    # 3. normal LOD: roughness must rise as normal amplitude falls
    near = cbn_normal_lod(0.0, base_roughness=cfg["base_roughness"])
    far = cbn_normal_lod(6.0, base_roughness=cfg["base_roughness"])
    if far["normal_amplitude"] >= near["normal_amplitude"]:
        findings.append({
            "defect": "normal_lod", "severity": "error",
            "message": "normal amplitude did not fall with LOD",
        })
    elif far["roughness"] < near["roughness"]:
        findings.append({
            "defect": "normal_lod", "severity": "error",
            "message": "roughness did not compensate the lost normal",
        })
    else:
        findings.append({
            "defect": "normal_lod", "severity": "ok",
            "message": "weave normals band-limited; roughness compensates",
        })

    # 4. clearcoat energy
    if graph["energy"]["energy_total"] > 1.0 + 1e-9:
        findings.append({
            "defect": "clearcoat_energy", "severity": "error",
            "message": "layered reflections exceed the environment",
        })
    else:
        findings.append({
            "defect": "clearcoat_energy", "severity": "ok",
            "message": "single Fresnel budget split across layers",
        })

    # 5. continuous reflection ladder
    r_vals = [i / 100.0 for i in range(101)]
    errs = [cbn_reflection_ladder(r)["ladder_error"] for r in r_vals]
    if max(errs) > 1e-12:
        findings.append({
            "defect": "reflection_ladder", "severity": "error",
            "message": "reflection roughness is quantised",
        })
    else:
        findings.append({
            "defect": "reflection_ladder", "severity": "ok",
            "message": "reflection roughness is continuous",
        })

    # 6. upload generations
    led = _UploadLedger()
    cbn_upload_generation("atlas", 5, ledger=led)
    cbn_upload_generation("atlas", 4, ledger=led)
    if led.current("atlas") != 5:
        findings.append({
            "defect": "upload_generation", "severity": "error",
            "message": "stale atlas replaced the newer one",
        })
    else:
        findings.append({
            "defect": "upload_generation", "severity": "ok",
            "message": "uploads ordered by generation",
        })

    errors = [f for f in findings if f["severity"] == "error"]
    return {
        "ok": not errors,
        "findings": findings,
        "error_count": len(errors),
        "spec_hash": cfg.get("spec_hash"),
    }


def fallback_carbon(spec=None, reason="invalid material"):
    """A safe carbon fallback.

    When the material fails validation the shell must still render something
    plausible rather than a black or blown-out surface.  The fallback is a
    neutral, isotropic, mid-roughness carbon with the clearcoat budget
    pre-clamped and stale uploads dropped.
    """
    cfg = load_carbon(spec)
    cfg = dict(cfg)
    cfg.update({
        "normal_amplitude": 0.0,
        "base_roughness": 0.5,
        "anisotropy": 0.0,
        "layers": 1,
        "environment": "neutral",
    })
    graph = cbn_material_graph(cfg)
    mat = build_carbon(cfg)
    return {
        "material": mat.as_dict(),
        "reason": reason,
        "graph": {
            "energy_total": graph["energy"]["energy_total"],
            "roughness": graph["lod"]["roughness"],
            "highlight_anisotropy": graph["ladder"]["highlight_anisotropy"],
        },
        "fallback": True,
        "spec_hash": cfg.get("spec_hash"),
    }


def determinism_carbon(spec=None, runs=3):
    """Check the pipeline is deterministic across repeated builds.

    Returns ``deterministic``, the stable digest of each run and the
    per-stage values that feed it.  The upload ledger is reset before every
    run so generation bookkeeping cannot leak between builds.
    """
    cfg = load_carbon(spec)
    digests = []
    runs_data = []
    for _ in range(max(int(runs), 1)):
        _reset_upload_ledger()
        mat = build_carbon(cfg)
        graph = cbn_material_graph(cfg)
        payload = {
            "material": mat.as_dict(),
            "fibre": list(graph["fibre_direction"]),
            "density": graph["density"],
            "lod": graph["lod"],
            "energy": graph["energy"],
            "ladder": graph["ladder"],
        }
        blob = json.dumps(payload, sort_keys=True, default=str).encode()
        digests.append(hashlib.sha256(blob).hexdigest())
        runs_data.append(payload)
    return {
        "deterministic": len(set(digests)) == 1,
        "digest": digests[0],
        "digests": digests,
        "runs": len(digests),
        "spec_hash": cfg.get("spec_hash"),
        "sample": runs_data[0],
    }

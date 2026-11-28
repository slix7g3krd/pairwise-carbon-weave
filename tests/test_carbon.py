import pytest
import graphics.carbon as mod

CASES = [
    ("cbn_fiber_world", (1,)),
    ("cbn_weave_density", (1,)),
    ("cbn_normal_lod", (1,)),
    ("cbn_clearcoat_energy", (1,)),
    ("cbn_reflection_ladder", (1,)),
    ("cbn_upload_generation", (1,)),
    ("cbn_material_graph", (1,)),
    ("load_carbon", (1,)),
    ("build_carbon", (1,)),
    ("shade_carbon", (1,)),
    ("validate_carbon", (1,)),
    ("metrics_carbon", (1,)),
    ("audit_carbon", (1,)),
    ("fallback_carbon", (1,)),
    ("determinism_carbon", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None

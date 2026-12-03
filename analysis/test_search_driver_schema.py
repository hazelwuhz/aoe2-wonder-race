#!/usr/bin/env python3
"""Tests for search_driver policy-vector schema: bounds must come from the binary."""
import json
import os
import stat
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def fail(msg):
    print(msg)
    return 1


def _make_fake_binary(tmpdir, n, lo, hi, integer, suffix=""):
    """Write an executable Python stub that responds to `policy_bounds`."""
    path = os.path.join(tmpdir, f"fake_aoe2sim{suffix}")
    script = (
        "#!/usr/bin/env python3\n"
        "import sys, json\n"
        "if len(sys.argv) > 1 and sys.argv[1] == 'policy_bounds':\n"
        f"    print(json.dumps({{'n': {n}, 'lo': {lo}, 'hi': {hi}, 'integer': {integer}}}))\n"
    )
    with open(path, "w") as f:
        f.write(script)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _fresh_sd(binary):
    """Import (or re-import) search_driver with AOE_BIN set to `binary`."""
    os.environ["AOE_BIN"] = binary
    if "search_driver" in sys.modules:
        del sys.modules["search_driver"]
    import search_driver as sd
    return sd


def test_schema_captures_binary_bounds():
    with tempfile.TemporaryDirectory() as tmpdir:
        bin_path = _make_fake_binary(tmpdir, 3, [0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [0, 1, 0])
        sd = _fresh_sd(bin_path)
        schema = sd.binary_schema()
        if schema["n"] != 3:
            return fail(f"schema n: expected 3, got {schema['n']}")
        if schema["lo"] != [0.0, 0.0, 0.0]:
            return fail(f"schema lo: expected [0,0,0], got {schema['lo']}")
        if schema["hi"] != [1.0, 2.0, 3.0]:
            return fail(f"schema hi: expected [1,2,3], got {schema['hi']}")
        if schema["integer"] != [0, 1, 0]:
            return fail(f"schema integer: expected [0,1,0], got {schema['integer']}")
        if "bounds_sha256" not in schema:
            return fail("schema missing bounds_sha256")
        if "binary_sha256" not in schema:
            return fail("schema missing binary_sha256")
        print("PASS: schema captures binary bounds")
        return 0


def test_compatible_schemas_pass():
    with tempfile.TemporaryDirectory() as tmpdir:
        bin_a = _make_fake_binary(tmpdir, 3, [0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [0, 1, 0], "_a")
        bin_b = _make_fake_binary(tmpdir, 3, [0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [0, 1, 0], "_b")
        sd = _fresh_sd(bin_a)
        schema_a = sd.binary_schema(bin_a)
        schema_b = sd.binary_schema(bin_b)
        try:
            sd.assert_compatible(schema_a, schema_b, "bin_a", "bin_b")
        except RuntimeError as e:
            return fail(f"FAIL: compatible schemas raised RuntimeError: {e}")
        print("PASS: identical bounds pass assert_compatible")
        return 0


def test_different_bounds_raises():
    """Same N but different hi[2] — same length, different meanings."""
    with tempfile.TemporaryDirectory() as tmpdir:
        bin_a = _make_fake_binary(tmpdir, 3, [0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [0, 1, 0], "_a")
        bin_b = _make_fake_binary(tmpdir, 3, [0.0, 0.0, 0.0], [1.0, 2.0, 99.0], [0, 1, 0], "_b")
        sd = _fresh_sd(bin_a)
        schema_a = sd.binary_schema(bin_a)
        schema_b = sd.binary_schema(bin_b)
        try:
            sd.assert_compatible(schema_a, schema_b, "bin_a", "bin_b")
            return fail("FAIL: should have raised RuntimeError for differing hi")
        except RuntimeError:
            print("PASS: different bounds raises RuntimeError")
            return 0


def test_different_n_raises():
    with tempfile.TemporaryDirectory() as tmpdir:
        bin_a = _make_fake_binary(tmpdir, 3, [0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [0, 1, 0], "_a")
        bin_b = _make_fake_binary(tmpdir, 4, [0.0]*4, [1.0, 2.0, 3.0, 4.0], [0, 1, 0, 0], "_b")
        sd = _fresh_sd(bin_a)
        schema_a = sd.binary_schema(bin_a)
        schema_b = sd.binary_schema(bin_b)
        try:
            sd.assert_compatible(schema_a, schema_b, "bin_a", "bin_b")
            return fail("FAIL: should have raised RuntimeError for differing N")
        except RuntimeError:
            print("PASS: different N raises RuntimeError")
            return 0


def test_header_fallback_for_legacy_binary():
    """An older binary that exits non-zero for policy_bounds falls back to header parse."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Fake binary: does NOT respond to policy_bounds (non-zero exit code)
        path = os.path.join(tmpdir, "fake_legacy")
        with open(path, "w") as f:
            f.write("#!/usr/bin/env python3\nimport sys; sys.exit(1)\n")
        os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
        # Place a matching search_space.hpp in the same directory so _parse_header works
        hpp = (
            "constexpr int NCOORD = 2;\n"
            "double BOX_LO[NCOORD] = {0.0, 1.0};\n"
            "double BOX_HI[NCOORD] = {5.0, 10.0};\n"
            "double BOX_INT[NCOORD] = {0, 1};\n"
        )
        with open(os.path.join(tmpdir, "search_space.hpp"), "w") as f:
            f.write(hpp)
        sd = _fresh_sd(path)
        schema = sd.binary_schema(path)
        if schema["source"] != "header":
            return fail(f"Expected source='header', got {schema['source']!r}")
        if schema["n"] != 2:
            return fail(f"Expected n=2, got {schema['n']}")
        if schema["lo"] != [0.0, 1.0]:
            return fail(f"Expected lo=[0,1], got {schema['lo']}")
        print("PASS: legacy binary falls back to header parse")
        return 0


def test_missing_aoe_bin_raises():
    saved = os.environ.pop("AOE_BIN", None)
    if "search_driver" in sys.modules:
        del sys.modules["search_driver"]
    try:
        import search_driver  # noqa: F401
        return fail("FAIL: missing AOE_BIN should have raised EnvironmentError")
    except EnvironmentError:
        print("PASS: missing AOE_BIN raises EnvironmentError")
        return 0
    finally:
        if saved is not None:
            os.environ["AOE_BIN"] = saved
        if "search_driver" in sys.modules:
            del sys.modules["search_driver"]


def main():
    results = [
        test_missing_aoe_bin_raises(),
        test_schema_captures_binary_bounds(),
        test_compatible_schemas_pass(),
        test_different_bounds_raises(),
        test_different_n_raises(),
        test_header_fallback_for_legacy_binary(),
    ]
    n_fail = sum(r != 0 for r in results)
    if n_fail:
        print(f"\n{n_fail}/{len(results)} tests FAILED")
        return 1
    print(f"\nAll {len(results)} tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

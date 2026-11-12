"""`Observation.set_gains`: an edited gain table becomes the one the data are calibrated with."""

import numpy as np
import pytest

import difmapy
from difmapy.io.solutions import from_gain_table


def _selfcalibrated(path):
    from conftest import FLUX, X0_MAS, Y0_MAS
    o = difmapy.load(path)
    o.select("I")
    o.addcmp(FLUX, X0_MAS, Y0_MAS)
    o.selfcal(amp=True, phase=True, quiet=False, verbose=False)
    return o


def test_an_edited_table_calibrates_the_data_and_exports_as_such(corrupted_uvfits_file):
    o = _selfcalibrated(corrupted_uvfits_file[0])
    mark = o.gain_snapshot()
    before = o.moddif()["chisq"]
    o.set_gains(mark["amp"] * 2.0)
    sol = from_gain_table(o, since=mark)
    assert np.allclose(sol.amp[sol.used], 2.0, rtol=1e-5)
    assert not np.isclose(o.moddif()["chisq"], before, rtol=1e-3)
    o.set_gains(mark["amp"], mark["phs"])
    assert np.isclose(o.moddif()["chisq"], before, rtol=1e-5)


def test_the_shape_is_checked(corrupted_uvfits_file):
    o = _selfcalibrated(corrupted_uvfits_file[0])
    mark = o.gain_snapshot()
    with pytest.raises(ValueError, match="shape"):
        o.set_gains(mark["amp"][:, :, :-1])

import numpy as np
import pytest

from stemvision.metrics import evaluate, rmsd
from stemvision.structure import Structure, format_answer, parse_answer, parse_formula

# a row of the dataset, with the last sentence glued to the last atom
TEXT = "\n4.51 4.51 21.08\n90 90 90\nCu 0.966 0.966 0.500\nS 0.467 0.947 0.500\nS 0.947 0.467 0.500\nCa 0.440 0.440 0.412\nBr 0.027 0.027 0.349\nCa 0.440 0.440 0.588\nBr 0.027 0.027 0.651. The miller index is (0 0 1). "
MOS2 = Structure([3.3, 3.3, 18, 90, 90, 120], ["Mo", "S", "S"], [[0, 0, .5], [2 / 3, 1 / 3, .59], [2 / 3, 1 / 3, .41]])


def test_read_and_write_the_dataset_format():
    s = parse_answer(TEXT)
    assert s.species == ["Cu", "S", "S", "Ca", "Br", "Ca", "Br"] and s.miller == (0, 0, 1)
    assert np.allclose(s.lattice, [4.51, 4.51, 21.08, 90, 90, 90]) and np.allclose(s.frac[-1], [0.027, 0.027, 0.651])
    again = parse_answer(format_answer(s))
    assert again.species == s.species and np.allclose(again.frac, s.frac) and np.allclose(again.lattice, s.lattice)
    with pytest.raises(ValueError):
        parse_answer("no structure here 1 2 3")


def test_formula_from_the_prompt():
    assert parse_formula("The chemical formula is Ca2CuS2Br2. Generate atomic structure") == {"Ca": 2, "Cu": 1, "S": 2, "Br": 2}
    assert parse_formula("no formula") == {}


def test_rmsd_ignores_shift_and_order_of_atoms():
    p = Structure(MOS2.lattice, ["S", "Mo", "S"], MOS2.frac[[2, 0, 1]] + [0.31, 0.77, 0.0])
    assert rmsd(p, MOS2) < 1e-6


def test_rmsd_of_a_height_error():
    p = Structure(MOS2.lattice, MOS2.species, MOS2.frac + [[0, 0, 0], [0, 0, 0.01], [0, 0, -0.01]])
    assert rmsd(p, MOS2, use_z=False) < 1e-6 and np.isclose(rmsd(p, MOS2), 0.18 * np.sqrt(2 / 3))


def test_wrong_elements_have_no_rmsd():
    p = Structure(MOS2.lattice, ["Mo", "S", "Se"], MOS2.frac)
    assert np.isnan(rmsd(p, MOS2))
    r = evaluate([MOS2, p], [MOS2, MOS2])
    assert r["correct_elements"] == 0.5 and r["rmsd_xyz_mean"] < 1e-6


def test_heights_of_a_layer_across_the_cell_border():
    moved = Structure(MOS2.lattice, MOS2.species, (MOS2.frac + [0, 0, 0.5]) % 1)
    assert np.allclose(moved.heights(), MOS2.heights()) and np.isclose(np.ptp(moved.heights()), 0.18 * 18)

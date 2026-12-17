import numpy as np
import torch

from stemvision.fit import fit_image
from stemvision.heights import Batch, HeightNet, corrected, prepare
from stemvision.metrics import rmsd
from stemvision.peaks import find_peaks
from stemvision.simulate import simulate_haadf
from stemvision.structure import Structure
from stemvision.templates import assign_species, formula_compatible

TRUE = Structure([3.6, 4.4, 18, 90, 90, 90], ["Mo", "W"], [[0.1, 0.2, 0.5], [0.55, 0.72, 0.52]])


def image(s, x=13, y=22):
    big = simulate_haadf(s, 0.05, (340, 340))[y:y + 256, x:x + 256]
    return np.round(255 * (big - big.min()) / np.ptp(big)).astype(np.uint8)


def test_peaks_are_at_the_atoms():
    peaks = find_peaks(image(TRUE)) + [13, 22]
    cell = TRUE.lattice[:2] / 0.05
    d = (peaks[:, None] / cell - TRUE.frac[None, :, :2] + 0.5) % 1 - 0.5
    error = np.linalg.norm(d * cell, axis=-1).min(1)
    inside = ((peaks > [33, 42]) & (peaks < [249, 258])).all(1)
    assert inside.sum() >= 10 and error[inside].max() < 1  # pixels


def test_fit_corrects_lattice_and_xy_and_rejects_the_wrong_template():
    near = Structure([3.75, 4.3, 18, 90, 90, 90], ["Mo", "W"], [[0.1, 0.2, 0.5], [0.6, 0.7, 0.52]])
    wrong = Structure([3.6, 4.4, 18, 90, 90, 90], ["Mo", "W"], [[0.1, 0.2, 0.5], [0.1, 0.7, 0.52]])
    fits = fit_image((image(TRUE), [(wrong, 0.0, 1.0, ["Mo", "W"]), (near, 0.0, 0.9, ["Mo", "W"])]), n_refine=6)
    best = max(fits, key=lambda c: c["ncc"])["structure"]
    assert np.abs(best.lattice[:2] - TRUE.lattice[:2]).max() < 0.01
    assert rmsd(best, TRUE, use_z=False) < 0.02


def candidate(flip=1):
    s = Structure([3.2, 3.2, 18, 90, 90, 120], ["W", "Se", "S"], [[0, 0, .5], [2 / 3, 1 / 3, .5 + .09 * flip], [2 / 3, 1 / 3, .5 - .08 * flip]])
    return {"structure": s, "ncc": 0.98, "chem": 0.5, "sim": 0.9, "usual": True, "gamma_stored": 119.0, "template_lattice": s.lattice,
            "template_species": ["Mo", "S", "S"]}


def test_height_model_turns_with_the_layer():
    torch.manual_seed(0)
    net = HeightNet().eval()
    for l in net.layers:
        torch.nn.init.normal_(l.step.weight)  # an untrained network changes nothing
    up, down = (net(Batch([prepare(([candidate(f)], None))], "cpu"))[0].detach().numpy() for f in (1, -1))
    assert np.allclose(up, -down, atol=1e-4) and np.abs(up - candidate()["structure"].heights()).max() > 1e-3


def test_corrected_structure():
    c, z = candidate(), np.array([0.0, 1.7, -1.5])
    s = corrected(c, z)
    assert s.lattice[5] == 119 and np.allclose(s.heights(), z - z.mean())  # gamma as stored for the template


def test_elements_go_to_chemically_similar_sites():
    t = Structure([3, 3, 18, 90, 90, 120], ["Hf", "I", "S"] * 2, np.zeros((6, 3)))
    assert formula_compatible(t, {"Hf": 1, "S": 1, "I": 1}) and not formula_compatible(t, {"Hf": 1, "S": 2})
    assert assign_species(t, {"Zr": 1, "Cl": 1, "O": 1}) == ["Zr", "Cl", "O"] * 2
    assert assign_species(t, {"Ti": 1, "Te": 1, "I": 1}) == ["Ti", "I", "Te"] * 2  # Ti is lighter but still the metal
